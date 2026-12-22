# Live HTTP streaming bridge between train.py and the WebGL2 FlashSplat viewer.
#
# Zero external dependencies (stdlib ThreadingHTTPServer + NumPy/PyTorch).
# All GPU tensor reads happen ONLY on the main training thread inside
# LiveViewerServer.on_iteration() under torch.no_grad(), and ONLY while a
# browser client is actively polling /api/live/status, so unattended batch
# runs pay zero serialization overhead and training RNG state is untouched.

import io
import json
import mimetypes
import os
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch

try:
    from utils.fourdsh import BAND_CHAIN_4D
except ImportError:
    BAND_CHAIN_4D = (3, 5, 7, 16, 16)


def _chain_for(rest_rows, is_4d):
    ladder = BAND_CHAIN_4D if is_4d else tuple(2 * l + 1 for l in range(1, 13))
    chain = []
    for rows in ladder:
        chain.append(rows)
        if sum(chain) == rest_rows:
            return tuple(chain)
        if sum(chain) > rest_rows:
            break
    raise ValueError(f"Unsupported rest row count {rest_rows} (is_4d={is_4d})")


def _pack_npz_stored(arrays):
    """Build an uncompressed .npz archive directly in RAM without temp files."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arr), allow_pickle=False)
            zf.writestr(f"{name}.npy", member.getvalue())
    return out.getvalue()


@torch.no_grad()
def _quick_level_stats(gaussians, chain_tuple, max_rows):
    """Fast GPU-only level histogram and active row share (~40 us)."""
    n = int(gaussians._xyz.shape[0])
    if n == 0 or max_rows <= 0:
        return [n] + [0] * len(chain_tuple), 0.0
    prefix_list = [0]
    for r in chain_tuple:
        prefix_list.append(prefix_list[-1] + r)
    lvl_t = getattr(gaussians, "csa_levels", None)
    if lvl_t is not None:
        lvls = lvl_t.detach().to(torch.long).clamp(0, len(chain_tuple))
        hist = torch.bincount(lvls, minlength=len(chain_tuple) + 1).cpu().tolist()
    else:
        active_lvl = min(len(chain_tuple), max(0, int(getattr(gaussians, "csa_active_level", len(chain_tuple)))))
        hist = [0] * (len(chain_tuple) + 1)
        hist[active_lvl] = n
    active_rows = sum(hist[lvl] * prefix_list[lvl] for lvl in range(len(hist)))
    return hist, float(active_rows / (n * max_rows))


@torch.no_grad()
def snapshot_cps_npz(gaussians):
    """Serialize current GaussianModel into FlashSplat's cps_export.npz byte format."""
    n = int(gaussians._xyz.shape[0])
    is_4d = getattr(gaussians, "gaussian_dim", 3) == 4
    max_rows = int(gaussians.get_max_sh_channels - 1)
    chain_tuple = _chain_for(max_rows, is_4d) if max_rows > 0 else ()
    chain = np.asarray(chain_tuple, dtype=np.int16)
    prefix_list = [0]
    for r in chain_tuple:
        prefix_list.append(prefix_list[-1] + r)

    if getattr(gaussians, "csa_storage", "dense") == "packed" and getattr(gaussians, "_sh_packed", None) is not None:
        levels_gpu = gaussians.csa_levels.detach().to(torch.uint8)
        levels = levels_gpu.cpu().numpy()
        sh_packed = gaussians._sh_packed.detach().contiguous().cpu().numpy().astype(np.float32, copy=False)
    else:
        rest = gaussians._features_rest.detach()
        dev = rest.device
        if getattr(gaussians, "csa_levels", None) is not None:
            levels_long = gaussians.csa_levels.detach().to(device=dev, dtype=torch.long).clamp(0, len(chain_tuple))
        else:
            active_lvl = min(len(chain_tuple), max(0, int(getattr(gaussians, "csa_active_level", len(chain_tuple)))))
            levels_long = torch.full((n,), active_lvl, device=dev, dtype=torch.long)
        levels = levels_long.to(torch.uint8).cpu().numpy()
        prefix_gpu = torch.tensor(prefix_list, device=dev, dtype=torch.long)
        lengths = prefix_gpu[levels_long]
        total = int(lengths.sum().item())
        if total == 0:
            sh_packed = np.zeros((0, 3), dtype=np.float32)
        elif total == n * max_rows:
            sh_packed = rest.reshape(total, 3).contiguous().cpu().numpy().astype(np.float32, copy=False)
        else:
            owners = torch.repeat_interleave(torch.arange(n, device=dev, dtype=torch.long), lengths, output_size=total)
            starts = torch.cumsum(lengths, dim=0) - lengths
            within = torch.arange(total, device=dev, dtype=torch.long) - torch.repeat_interleave(starts, lengths, output_size=total)
            sh_packed = rest[owners, within].contiguous().cpu().numpy().astype(np.float32, copy=False)

    arrays = {
        "chain": chain,
        "levels": levels,
        "sh_packed": sh_packed,
        "xyz": gaussians._xyz.detach().cpu().numpy().astype(np.float32, copy=False),
        "dc": gaussians._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy().astype(np.float32, copy=False),
        "opacity": gaussians._opacity.detach().cpu().numpy().astype(np.float32, copy=False),
        "scale": gaussians._scaling.detach().cpu().numpy().astype(np.float32, copy=False),
        "rot": gaussians._rotation.detach().cpu().numpy().astype(np.float32, copy=False),
    }
    if is_4d:
        arrays["t_mean"] = gaussians._t.detach().cpu().numpy().astype(np.float32, copy=False)
        arrays["t_scale"] = gaussians._scaling_t.detach().cpu().numpy().astype(np.float32, copy=False)
        if getattr(gaussians, "rot_4d", False) and getattr(gaussians, "_rotation_r", None) is not None:
            arrays["rquat"] = gaussians._rotation_r.detach().cpu().numpy().astype(np.float32, copy=False)

    hist = np.bincount(levels, minlength=len(chain_tuple) + 1).tolist()
    denom = n * max_rows
    active_ratio = float(sh_packed.shape[0] / denom) if denom > 0 else 0.0
    return _pack_npz_stored(arrays), hist, active_ratio


class LiveViewerServer:
    """Serves viewer/ and streams live CPS snapshots + telemetry from train.py."""

    def __init__(self, host="127.0.0.1", port=6010, interval_sec=2.0, viewer_dir=None):
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.interval_sec = max(0.25, float(interval_sec))
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.viewer_dir = viewer_dir or os.path.join(repo_root, "viewer")

        self._cond = threading.Condition()
        self._cameras_bytes = None
        self._snapshot_bytes = None
        self._snapshot_version = 0
        self._snapshot_iter = 0
        self._last_snapshot_ts = 0.0
        self._last_poll_ts = 0.0
        self._force_snapshot = False
        self._paused = False
        self._pause_accum_sec = 0.0
        self._rate_iter = 0
        self._rate_ts = 0.0
        self._iter_per_sec = 0.0
        self._last_hist = None
        self._history = []
        self._events = []
        self._status = {
            "state": "initializing",
            "paused": False,
            "scene": "",
            "iteration": 0,
            "total_iterations": 0,
            "iter_per_sec": 0.0,
            "loss": 0.0,
            "ema_loss": 0.0,
            "num_gaussians": 0,
            "levels": [],
            "active_ratio": 0.0,
            "elapsed_sec": 0.0,
            "snapshot_version": 0,
            "snapshot_iter": 0,
            "snapshot_bytes": 0,
            "has_cameras": False,
            "history": [],
            "events": [],
        }
        self._httpd = None
        self._thread = None

    def start(self):
        if self.requested_port <= 0:
            return False
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_cors(self, cache="no-store"):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "*")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                if cache:
                    self.send_header("Cache-Control", cache)

            def _reply(self, code, body_bytes, content_type, cache="no-store", extra_headers=None):
                self.send_response(code)
                self._send_cors(cache=cache)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body_bytes)))
                for hk, hv in (extra_headers or {}).items():
                    self.send_header(hk, hv)
                self.end_headers()
                if body_bytes:
                    self.wfile.write(body_bytes)

            def do_OPTIONS(self):
                self.send_response(204)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                parsed = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                if parsed.path == "/api/live/request_snapshot":
                    with server_ref._cond:
                        server_ref._last_poll_ts = time.monotonic()
                        server_ref._force_snapshot = True
                        server_ref._cond.notify_all()
                    self._reply(200, b'{"ok":true}', "application/json")
                elif parsed.path == "/api/live/control":
                    try:
                        data = json.loads(raw_body.decode("utf-8"))
                    except Exception:
                        data = {}
                    with server_ref._cond:
                        if "paused" in data:
                            server_ref._paused = bool(data["paused"])
                            server_ref._status["paused"] = server_ref._paused
                            if server_ref._paused:
                                server_ref._force_snapshot = True
                        server_ref._cond.notify_all()
                        resp = json.dumps({"ok": True, "paused": server_ref._paused}).encode("utf-8")
                    self._reply(200, resp, "application/json")
                else:
                    self._reply(404, b'{"error":"not found"}', "application/json")

            def do_GET(self):
                parsed = urlparse(self.path)
                route = parsed.path

                if route == "/api/live/status":
                    with server_ref._cond:
                        server_ref._last_poll_ts = time.monotonic()
                        payload = json.dumps(server_ref._status).encode("utf-8")
                    self._reply(200, payload, "application/json")
                    return

                if route == "/api/live/cameras.json":
                    with server_ref._cond:
                        cam = server_ref._cameras_bytes
                    if cam is None:
                        self._reply(404, b'{"error":"no cameras"}', "application/json")
                    else:
                        self._reply(200, cam, "application/json")
                    return

                if route == "/api/live/snapshot.npz":
                    with server_ref._cond:
                        server_ref._last_poll_ts = time.monotonic()
                        if server_ref._snapshot_bytes is None:
                            server_ref._force_snapshot = True
                            server_ref._cond.wait(timeout=2.5)
                        snap = server_ref._snapshot_bytes
                        scene_slug = (server_ref._status.get("scene") or "flash4dgs").replace("/", "-")
                        it = server_ref._snapshot_iter
                    if snap is None:
                        self._reply(503, b'{"error":"snapshot pending"}', "application/json")
                    else:
                        self._reply(
                            200, snap, "application/octet-stream",
                            extra_headers={"Content-Disposition": f'inline; filename="{scene_slug}-iter{it}-cps.npz"'},
                        )
                    return

                if route == "/" and not parsed.query:
                    target = "/train.html?live=self" if os.path.isfile(os.path.join(server_ref.viewer_dir, "train.html")) else "/?live=self"
                    self.send_response(302)
                    self._send_cors()
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                rel = "index.html" if route in ("/", "/index.html") else route.lstrip("/")
                full = os.path.realpath(os.path.join(server_ref.viewer_dir, rel))
                root = os.path.realpath(server_ref.viewer_dir)
                if not (full == root or full.startswith(root + os.sep)) or not os.path.isfile(full):
                    self._reply(404, b"Not found", "text/plain; charset=utf-8")
                    return
                ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                if full.endswith((".js", ".mjs")):
                    ctype = "text/javascript; charset=utf-8"
                elif full.endswith(".css"):
                    ctype = "text/css; charset=utf-8"
                elif full.endswith(".html"):
                    ctype = "text/html; charset=utf-8"
                with open(full, "rb") as f:
                    data = f.read()
                self._reply(200, data, ctype, cache="no-cache")

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.requested_port), Handler)
        except OSError:
            self._httpd = ThreadingHTTPServer((self.host, 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="flashsplat-live", daemon=True)
        self._thread.start()
        shown_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        print(f"[FlashSplat live] http://{shown_host}:{self.port}  "
              f"(or connect from website with ?live=http://{shown_host}:{self.port})")
        return True

    def configure_scene(self, scene, gaussians, total_iterations, scene_name=""):
        if self._httpd is None:
            return
        cam_path = os.path.join(scene.model_path, "cameras.json")
        cam_bytes = None
        if os.path.isfile(cam_path):
            with open(cam_path, "rb") as f:
                cam_bytes = f.read()
        label = scene_name or os.path.basename(os.path.normpath(scene.model_path)) or "training"
        npz_bytes, hist, active_ratio = snapshot_cps_npz(gaussians)
        now = time.monotonic()
        with self._cond:
            self._cameras_bytes = cam_bytes
            self._snapshot_bytes = npz_bytes
            self._snapshot_version = 1
            self._snapshot_iter = 0
            self._last_snapshot_ts = now
            self._rate_iter = 0
            self._rate_ts = now
            self._last_hist = list(hist)
            self._history = []
            self._events = []
            self._status.update({
                "state": "training",
                "paused": self._paused,
                "scene": label,
                "iteration": 0,
                "total_iterations": int(total_iterations),
                "iter_per_sec": 0.0,
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
                "levels": hist,
                "active_ratio": active_ratio,
                "snapshot_version": 1,
                "snapshot_iter": 0,
                "snapshot_bytes": len(npz_bytes),
                "has_cameras": cam_bytes is not None,
                "history": self._history,
                "events": self._events,
            })
            self._cond.notify_all()

    @torch.no_grad()
    def on_iteration(self, iteration, total_iterations, loss_val, ema_loss_val, elapsed_sec, gaussians):
        if self._httpd is None:
            return
        now = time.monotonic()
        n = int(gaussians._xyz.shape[0])
        is_4d = getattr(gaussians, "gaussian_dim", 3) == 4
        max_rows = int(gaussians.get_max_sh_channels - 1)
        chain_tuple = _chain_for(max_rows, is_4d) if max_rows > 0 else ()

        dt_rate = now - self._rate_ts
        if dt_rate >= 0.5:
            inst_rate = (iteration - self._rate_iter) / dt_rate
            self._iter_per_sec = inst_rate if self._iter_per_sec <= 0 else 0.7 * self._iter_per_sec + 0.3 * inst_rate
            self._rate_iter = iteration
            self._rate_ts = now

        sample_due = (iteration == 1 or iteration % 20 == 0 or iteration == total_iterations)
        hist = self._status["levels"]
        active_ratio = self._status["active_ratio"]
        promoted = False
        if sample_due:
            hist, active_ratio = _quick_level_stats(gaussians, chain_tuple, max_rows)
            if self._last_hist is not None and sum(i * c for i, c in enumerate(hist)) > sum(i * c for i, c in enumerate(self._last_hist)):
                # Only count genuine higher-band activations (non-L0 fraction increased by >0.05%)
                prev_hi = sum(self._last_hist[1:]) / max(1, sum(self._last_hist))
                curr_hi = sum(hist[1:]) / max(1, sum(hist))
                if curr_hi > prev_hi + 5e-4:
                    promoted = True
            self._last_hist = list(hist)

        with self._cond:
            client_watching = (now - self._last_poll_ts) < 10.0
            force = self._force_snapshot
            due = force or (client_watching and ((now - self._last_snapshot_ts) >= self.interval_sec or promoted or iteration == total_iterations))

        if due:
            npz_bytes, hist, active_ratio = snapshot_cps_npz(gaussians)
            self._last_hist = list(hist)

        adj_elapsed = max(0.0, float(elapsed_sec) - self._pause_accum_sec)
        with self._cond:
            if sample_due or due:
                self._history.append([int(iteration), round(float(ema_loss_val), 5), int(n), round(float(active_ratio), 5)])
            if promoted:
                self._events.append({"iter": int(iteration), "active_ratio": round(float(active_ratio), 5), "levels": list(hist)})
            if due:
                self._force_snapshot = False
                self._snapshot_bytes = npz_bytes
                self._snapshot_version += 1
                self._snapshot_iter = int(iteration)
                self._last_snapshot_ts = now
            self._status.update({
                "state": "complete" if iteration >= total_iterations else "training",
                "paused": self._paused,
                "iteration": int(iteration),
                "total_iterations": int(total_iterations),
                "iter_per_sec": round(float(self._iter_per_sec), 1),
                "loss": float(loss_val),
                "ema_loss": float(ema_loss_val),
                "num_gaussians": n,
                "levels": hist,
                "active_ratio": active_ratio,
                "elapsed_sec": adj_elapsed,
                "snapshot_version": self._snapshot_version,
                "snapshot_iter": self._snapshot_iter,
                "snapshot_bytes": len(self._snapshot_bytes) if self._snapshot_bytes else 0,
                "history": self._history,
                "events": self._events,
            })
            self._cond.notify_all()

            if self._paused and iteration < total_iterations:
                pause_t0 = time.monotonic()
                while self._paused and self._httpd is not None:
                    if self._force_snapshot:
                        break
                    self._cond.wait(timeout=0.25)
                self._pause_accum_sec += time.monotonic() - pause_t0
                self._rate_ts = time.monotonic()
                self._rate_iter = iteration

    def mark_complete(self, gaussians=None, iteration=None, elapsed_sec=None):
        if self._httpd is None:
            return
        snap_tuple = snapshot_cps_npz(gaussians) if gaussians is not None else None
        with self._cond:
            self._paused = False
            self._status["state"] = "complete"
            self._status["paused"] = False
            if iteration is not None:
                self._status["iteration"] = int(iteration)
            if elapsed_sec is not None:
                self._status["elapsed_sec"] = max(0.0, float(elapsed_sec) - self._pause_accum_sec)
            if snap_tuple is not None:
                npz_bytes, hist, active_ratio = snap_tuple
                self._snapshot_bytes = npz_bytes
                self._snapshot_version += 1
                self._snapshot_iter = int(self._status["iteration"])
                self._status.update({
                    "levels": hist,
                    "active_ratio": active_ratio,
                    "snapshot_version": self._snapshot_version,
                    "snapshot_iter": self._snapshot_iter,
                    "snapshot_bytes": len(npz_bytes),
                })
            self._cond.notify_all()

    def close(self):
        if self._httpd is not None:
            with self._cond:
                self._paused = False
                self._cond.notify_all()
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _self_check():
    class _Dummy4D:
        gaussian_dim = 4
        rot_4d = True
        csa_storage = "dense"
        get_max_sh_channels = 48

        def __init__(self):
            self._xyz = torch.randn(12, 3)
            self._features_dc = torch.randn(12, 1, 3)
            self._features_rest = torch.zeros(12, 47, 3)
            self.csa_levels = torch.tensor([0, 0, 1, 2, 3, 4, 5, 0, 1, 3, 5, 2], dtype=torch.uint8)
            prefix = [0, 3, 8, 15, 31, 47]
            for i, lvl in enumerate(self.csa_levels.tolist()):
                if prefix[lvl] > 0:
                    self._features_rest[i, :prefix[lvl], :] = float(i + 1)
            self._opacity = torch.zeros(12, 1)
            self._scaling = torch.zeros(12, 3)
            self._rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 12)
            self._t = torch.linspace(0, 1, 12).unsqueeze(1)
            self._scaling_t = torch.full((12, 1), -2.5)
            self._rotation_r = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 12)

    dummy = _Dummy4D()
    raw_npz, hist, ratio = snapshot_cps_npz(dummy)
    q_hist, q_ratio = _quick_level_stats(dummy, (3, 5, 7, 16, 16), 47)
    assert q_hist == hist and abs(q_ratio - ratio) < 1e-9
    loaded = np.load(io.BytesIO(raw_npz))
    assert tuple(loaded["chain"].tolist()) == (3, 5, 7, 16, 16)
    assert loaded["levels"].shape == (12,)
    assert loaded["sh_packed"].shape == (sum([0, 3, 8, 15, 31, 47][l] for l in dummy.csa_levels.tolist()), 3)
    assert hist == [3, 2, 2, 2, 1, 2]
    print("live_viewer self-check passed:", len(raw_npz), "bytes, active ratio", f"{ratio:.3f}")


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _self_check()
