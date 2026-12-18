"""COLMAP init cloud for a prepared N3DV scene (upstream RT-4DGS recipe).

The literature protocol initializes 4DGS from the COLMAP point cloud of
the first frame.  Poses are already known (transforms_train.json), so no
SfM is run: features + exhaustive matching, fixed-pose point
triangulation, then (with --dense, requires a CUDA colmap binary) the
upstream dense chain image_undistorter -> patch_match_stereo ->
stereo_fusion.  The cloud lands directly in our NGP frame; outliers are
radius-clipped, dense clouds are subsampled to --max_pts, and the result
replaces points3d.ply (previous file backed up once).

Usage: python scripts/n3v_colmap_init.py data/N3V/<scene> [--dense]
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
import pycolmap
from plyfile import PlyData, PlyElement

MAX_PTS = 300_000
RADIUS_CLIP = 30.0  # scene is pose-normalized to radius ~4; clip far outliers


def rotmat2qvec(R):
    """COLMAP-convention quaternion (qw, qx, qy, qz) from rotation matrix."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def main():
    scene = sys.argv[1].rstrip("/\\")
    # --frame N triangulates frame N instead of the first one; --out PATH writes
    # the cloud there (no points3d.ply replacement), so several frames' clouds
    # can be merged by the caller.
    FRAME = int(sys.argv[sys.argv.index("--frame") + 1]) if "--frame" in sys.argv else 0
    OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    with open(os.path.join(scene, "transforms_train.json")) as f:
        meta = json.load(f)
    fl, cx, cy = meta["fl_x"], meta["cx"], meta["cy"]
    w, h = int(meta["w"]), int(meta["h"])

    # First frame of every training camera, poses NGP c2w -> COLMAP w2c.
    frame0 = {}
    for fr in meta["frames"]:
        name = os.path.basename(fr["file_path"])
        if name.endswith(f"_{FRAME:04d}"):
            c2w = np.array(fr["transform_matrix"], dtype=np.float64)
            c2w[:3, 1:3] *= -1.0  # NGP (y up, z back) -> COLMAP (y down, z fwd)
            w2c = np.linalg.inv(c2w)
            frame0[name + ".png"] = w2c
    assert frame0, "no _0000 frames in transforms_train.json"
    print(f"[colmap-init] {len(frame0)} first-frame training views")

    work = tempfile.mkdtemp(prefix="n3v_colmap_")
    imgdir = os.path.join(work, "images")
    os.makedirs(imgdir)
    for name in frame0:
        shutil.copy2(os.path.join(scene, "images", name),
                     os.path.join(imgdir, name))

    db = os.path.join(work, "db.db")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{fl},{fl},{cx},{cy}"
    pycolmap.extract_features(
        db, imgdir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
    )
    pycolmap.match_exhaustive(db)

    # Text model with DB-assigned image ids and our fixed poses.
    conn = sqlite3.connect(db)
    db_images = conn.execute("SELECT image_id, name FROM images").fetchall()
    conn.close()
    model = os.path.join(work, "model")
    out = os.path.join(work, "out")
    os.makedirs(model)
    os.makedirs(out)
    with open(os.path.join(model, "cameras.txt"), "w") as f:
        f.write(f"1 PINHOLE {w} {h} {fl} {fl} {cx} {cy}\n")
    with open(os.path.join(model, "images.txt"), "w") as f:
        for image_id, name in db_images:
            w2c = frame0[name]
            q = rotmat2qvec(w2c[:3, :3])
            t = w2c[:3, 3]
            f.write(f"{image_id} {q[0]} {q[1]} {q[2]} {q[3]} "
                    f"{t[0]} {t[1]} {t[2]} 1 {name}\n\n")
    open(os.path.join(model, "points3D.txt"), "w").close()

    recon = pycolmap.Reconstruction(model)
    recon = pycolmap.triangulate_points(recon, db, imgdir, out)
    print(f"[colmap-init] triangulated {recon.num_points3D()} points")

    if "--dense" in sys.argv:
        # Upstream RT-4DGS n3v2blender.py chain, on the triangulated model.
        dense = os.path.join(work, "dense")
        subprocess.run(["colmap", "image_undistorter",
                        "--image_path", imgdir, "--input_path", out,
                        "--output_path", dense], check=True)
        subprocess.run(["colmap", "patch_match_stereo",
                        "--workspace_path", dense], check=True)
        fused = os.path.join(dense, "fused.ply")
        subprocess.run(["colmap", "stereo_fusion",
                        "--workspace_path", dense,
                        "--output_path", fused], check=True)
        ply = PlyData.read(fused)["vertex"]
        pts = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(
            np.float64)
        rgb = np.stack([ply["red"], ply["green"], ply["blue"]],
                       axis=1).astype(np.uint8)
        print(f"[colmap-init] dense fusion: {len(pts)} points")
    else:
        if recon.num_points3D() < 5000:
            raise SystemExit("suspiciously sparse triangulation; aborting")
        pts = np.array([p.xyz for p in recon.points3D.values()])
        rgb = np.array([p.color for p in recon.points3D.values()],
                       dtype=np.uint8)

    keep = np.linalg.norm(pts, axis=1) < RADIUS_CLIP
    pts, rgb = pts[keep], rgb[keep]
    if len(pts) > MAX_PTS:
        sel = np.random.default_rng(0).choice(
            len(pts), MAX_PTS, replace=False)
        pts, rgb = pts[sel], rgb[sel]
    print(f"[colmap-init] after clip/subsample: {len(pts)} points")
    dst = OUT or os.path.join(scene, "points3d.ply")
    backup = os.path.join(scene, "points3d_random.ply")
    if OUT is None and os.path.exists(dst) and not os.path.exists(backup):
        shutil.move(dst, backup)
    normals = np.zeros_like(pts)
    elems = np.empty(len(pts), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    elems[:] = list(map(tuple, np.hstack(
        [pts, normals, rgb]).tolist()))
    PlyData([PlyElement.describe(elems, "vertex")]).write(dst)
    lo, hi = pts.min(0).round(2), pts.max(0).round(2)
    print(f"[colmap-init] wrote {dst}  bbox {lo}..{hi}")
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
