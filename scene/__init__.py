#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import json
from contextlib import contextmanager
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON


def invalidate_stale_packed(point_cloud_path):
    """Remove a packed export superseded by a newly saved dense checkpoint."""
    for fname in ("cps_model.npz", "packed_model.npz"):
        packed_path = os.path.join(point_cloud_path, fname)
        if os.path.exists(packed_path):
            os.remove(packed_path)
            print(f"Removed stale CPS model at {packed_path}")


def invalidate_stale_csa_artifacts(point_cloud_path, keep_levels):
    """Drop exports/metadata that do not belong to the PLY just written."""
    invalidate_stale_packed(point_cloud_path)
    for lfname in ("prefix_levels.npy", "csa_levels.npy"):
        levels_path = os.path.join(point_cloud_path, lfname)
        if not keep_levels and os.path.exists(levels_path):
            os.remove(levels_path)
            print(f"Removed stale prefix levels at {levels_path}")
    # Split-unit masks are rewritten by csa_save_levels right after the PLY.
    units_path = os.path.join(point_cloud_path, "csa_units.npy")
    if os.path.exists(units_path):
        os.remove(units_path)


@contextmanager
def packed_load_override(force_dense=False, force_packed=False):
    """Temporarily override packed selection without leaking process state."""
    keys = ("CSA_FORCE_DENSE", "CSA_FORCE_PACKED")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ["CSA_FORCE_DENSE"] = "1" if force_dense else "0"
    os.environ["CSA_FORCE_PACKED"] = "1" if force_packed else "0"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def should_load_packed(point_cloud_path):
    """Keep native baselines dense unless packed loading is method-owned.

    A uniform FastGS/3DGS baseline may have a post-hoc packed export beside its
    native PLY for container diagnostics. Loading that file by default would
    quietly give the baseline our representation. The training-owned backend
    manifest is authoritative; a diagnostic uniform re-encode must opt in.
    """
    if os.environ.get("CSA_FORCE_DENSE") == "1":
        return False
    if os.environ.get("CSA_FORCE_PACKED") == "1":
        return True
    model_path = os.path.dirname(os.path.dirname(point_cloud_path))
    config_path = os.path.join(model_path, "backend_config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and bool(config.get("verified_growth") or config.get("csa"))


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], skip_train_cameras=False):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval, args.train_test_exp)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](
                args.source_path, args.white_background, args.depths, args.eval,
                num_pts=int(getattr(args, "num_random_pts", 100_000)),
                num_frames=int(getattr(args, "num_frames", -1)))
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        if float(getattr(args, "scene_extent", -1.0)) > 0:
            print(f"[scene] extent override {self.cameras_extent:.3f} -> {float(args.scene_extent):.3f}")
            self.cameras_extent = float(args.scene_extent)

        for resolution_scale in resolution_scales:
            # Rendering only the test split must not pay for (or hold in RAM)
            # thousands of cached training frames.
            if skip_train_cameras:
                self.train_cameras[resolution_scale] = []
            else:
                print("Loading Training Cameras")
                self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args, scene_info.is_nerf_synthetic, False)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args, scene_info.is_nerf_synthetic, True)

        if self.loaded_iter:
            pc_dir = os.path.join(self.model_path, "point_cloud",
                                  "iteration_" + str(self.loaded_iter))
            cps_candidate = os.path.join(pc_dir, "cps_model.npz")
            packed = cps_candidate if os.path.exists(cps_candidate) else os.path.join(pc_dir, "packed_model.npz")
            # Packed is a CSA-owned representation, not a free optimization for
            # native baselines. CSA_FORCE_PACKED=1 is reserved for an explicit
            # post-hoc common-encoding diagnostic.
            if os.path.exists(packed) and should_load_packed(pc_dir):
                print(f"Loading packed mixed-order model at {packed}")
                self.gaussians.load_packed(packed, args.train_test_exp)
            else:
                self.gaussians.load_ply(os.path.join(pc_dir, "point_cloud.ply"),
                                        args.train_test_exp)
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, scene_info.train_cameras, self.cameras_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        # If an output directory is reused across methods, neither an older
        # packed export nor its level map may shadow the PLY just written.
        invalidate_stale_csa_artifacts(
            point_cloud_path, keep_levels=self.gaussians.csa_levels is not None)
        exposure_dict = {
            image_name: self.gaussians.get_exposure_from_name(image_name).detach().cpu().numpy().tolist()
            for image_name in self.gaussians.exposure_mapping
        }

        with open(os.path.join(self.model_path, "exposure.json"), "w") as f:
            json.dump(exposure_dict, f, indent=2)

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
