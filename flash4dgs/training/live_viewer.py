# Live HTTP streaming bridge between train.py and the WebGL2 Flash4DGS viewer.
#
# Zero external dependencies (stdlib ThreadingHTTPServer + NumPy/PyTorch).
# All GPU tensor reads happen ONLY on the main training thread inside
# LiveViewerServer.on_iteration() under torch.no_grad(), and ONLY while a
# browser client is actively polling /api/live/status, so unattended batch
# runs pay zero serialization overhead and training RNG state is untouched.
#
# Band growth comes from the driver's own csa_trace.jsonl, one line per R/V
# audit. The level histogram stands in for it only while a run has no trace.

import io
import json
import math
import mimetypes
import os
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate
from urllib.parse import quote, urlparse

import numpy as np
import torch

from flash4dgs.model.fourdsh import BAND_CHAIN_4D

BAND_NAMES = ("A1", "A2", "A3", "T1", "T2")


def _finite(value):
    """JSON has no NaN: one diverged loss would make the whole status unreadable."""
    value = float(value)
    return value if math.isfinite(value) else None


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


def _row_share(hist, chain_tuple):
    """Active rest rows over all rest rows, from the Gaussians per band level."""
    # shortcut: split-unit arms own half bands, which a prefix level overstates; read csa_units to stream them
    rows = sum(count * held for count, held in zip(hist, accumulate(chain_tuple, initial=0)))
    return rows / max(1, sum(hist) * sum(chain_tuple))


@torch.no_grad()
def _quick_level_stats(gaussians, chain_tuple, max_rows):
    """Fast GPU-only level histogram and active row share (~40 us)."""
    n = int(gaussians._xyz.shape[0])
    if n == 0 or max_rows <= 0:
        return [n] + [0] * len(chain_tuple), 0.0
    lvl_t = getattr(gaussians, "csa_levels", None)
    if lvl_t is not None:
        lvls = lvl_t.detach().to(torch.long).clamp(0, len(chain_tuple))
        hist = torch.bincount(lvls, minlength=len(chain_tuple) + 1).cpu().tolist()
    else:
        active_lvl = min(len(chain_tuple), max(0, int(getattr(gaussians, "csa_active_level", len(chain_tuple)))))
        hist = [0] * (len(chain_tuple) + 1)
        hist[active_lvl] = n
    return hist, _row_share(hist, chain_tuple)


@torch.no_grad()
def snapshot_cps_npz(gaussians):
    """Serialize current GaussianModel into Flash4DGS cps_export.npz byte format."""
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


def _audit_record(row, hist, chain_tuple):
    """One csa_trace.jsonl row, or a stand-in for one, as the browser reads it."""
    counts = row.get("hist")
    levels = [int(counts.get(f"d{lvl}", 0)) for lvl in range(len(hist))] if counts else hist
    unit = row.get("target_unit")  # split-unit arms audit "T1l0".."T2l3" under target_band 100..110
    band = BAND_NAMES.index(unit[:2]) + 1 if unit else row.get("target_band")
    return {
        "iter": int(row["iter"]),
        "target_band": band,
        "band_name": unit or dict(enumerate(BAND_NAMES, 1)).get(band, "mixed"),
        "outcome": row["outcome"],
        "proposed_now": int(row.get("proposed_now") or 0),
        "promoted_now": int(row.get("promoted_now") or 0),
        "delta_v": row.get("delta_v"),
        "active_ratio": round(_row_share(levels, chain_tuple), 5),
        "levels": levels,
    }


class _Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows a second run would bind the same port and never be reached

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a closed tab is not an error
            super().handle_error(request, client_address)


class LiveViewerServer:
    """Serves viewer/ and streams live CPS snapshots + telemetry from train.py."""

    def __init__(self, host="127.0.0.1", port=6010, interval_sec=2.0, viewer_dir=None):
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.interval_sec = max(0.25, float(interval_sec))
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
        self._served_version = 0
        self._rate_iter = None
        self._rate_ts = 0.0
        self._iter_per_sec = 0.0
        self._last_hist = None
        self._last_version = None
        self._model_path = ""
        self._trace_path = ""
        self._trace_offset = 0
        self._planned = []
        self._audits = []
        self._history = []
        self._events = []
        self._evals = []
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
            "planned_events": [],
            "csa_state": self._csa_state(0),
            "evals": [],
            "latest_test_psnr": None,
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
                        snap, version = server_ref._snapshot_bytes, server_ref._snapshot_version
                        name = quote(f"{server_ref._status['scene'] or 'flash4dgs'}-iter{server_ref._snapshot_iter}-cps.npz", safe="")
                    if snap is None:
                        self._reply(503, b'{"error":"snapshot pending"}', "application/json")
                    else:
                        self._reply(
                            200, snap, "application/octet-stream",
                            extra_headers={"Content-Disposition": f"inline; filename*=UTF-8''{name}"},
                        )
                        with server_ref._cond:
                            server_ref._served_version = max(server_ref._served_version, version)
                            server_ref._cond.notify_all()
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
            self._httpd = _Server((self.host, self.requested_port), Handler)
        except OSError:
            self._httpd = _Server((self.host, 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="flash4dgs-live", daemon=True)
        self._thread.start()
        shown_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        print(f"[Flash4DGS live] http://{shown_host}:{self.port}  "
              f"(or connect from website with ?live=http://{shown_host}:{self.port})")
        return True

    def configure_scene(self, scene, gaussians, total_iterations, scene_name="", sh_driver=None):
        if self._httpd is None:
            return
        cam_path = os.path.join(scene.model_path, "cameras.json")
        cam_bytes = None
        if os.path.isfile(cam_path):
            with open(cam_path, "rb") as f:
                cam_bytes = f.read()
        planned = []
        # A dense run may reuse the folder of a CSA run, and a learned mask writes a plan it never audits.
        if getattr(gaussians, "csa_levels", None) is not None and getattr(sh_driver, "growth_rule", None) != "learned_mask":
            plan_path = os.path.join(scene.model_path, "csa_event_plan.json")
            if os.path.isfile(plan_path):
                with open(plan_path, encoding="utf-8") as f:
                    planned = json.load(f)["events"]
            elif sh_driver is not None:
                planned = sh_driver.planned_events()
        label = scene_name or os.path.basename(os.path.normpath(scene.model_path)) or "training"
        npz_bytes, hist, active_ratio = snapshot_cps_npz(gaussians)
        now = time.monotonic()
        with self._cond:
            self._cameras_bytes = cam_bytes
            self._snapshot_bytes = npz_bytes
            self._snapshot_version = 1
            self._snapshot_iter = 0
            self._last_snapshot_ts = now
            self._rate_iter = None
            self._last_hist = hist
            self._last_version = None
            self._model_path = scene.model_path
            self._trace_path = os.path.join(self._model_path, "csa_trace.jsonl")
            self._trace_offset = 0
            self._planned = planned
            self._audits = []
            self._history = []
            self._events = []
            self._evals = []
            self._status.update({
                "state": "training",
                "paused": self._paused,
                "scene": label,
                "iteration": 0,
                "total_iterations": int(total_iterations),
                "iter_per_sec": 0.0,
                "num_gaussians": int(gaussians._xyz.shape[0]),
                "levels": hist,
                "active_ratio": active_ratio,
                "snapshot_version": 1,
                "snapshot_iter": 0,
                "snapshot_bytes": len(npz_bytes),
                "has_cameras": cam_bytes is not None,
                "train_height": int(scene.getTrainCameras()[0].image_height),
                "tile_mult": float(gaussians.fastgs_mult),
                "history": self._history,
                "events": self._events,
                "planned_events": planned,
                "csa_state": self._csa_state(0, sh_driver),
                "evals": self._evals,
                "latest_test_psnr": None,
            })
            self._cond.notify_all()

    def _watching(self):
        return time.monotonic() - self._last_poll_ts < 10.0

    def _csa_state(self, iteration, sh_driver=None):
        """Where the run stands in its R/V audit schedule."""
        ahead = () if getattr(sh_driver, "stopped", False) else self._planned  # stopped: growth ran out of patience
        return {
            "enabled": sh_driver is not None or bool(self._planned or self._audits),
            "planned_count": len(self._planned),
            "next_event_iter": next((it for it in ahead if it > iteration), None),
            "audits_run": len(self._audits),
            "commits_accepted": sum(audit["promoted_now"] > 0 for audit in self._audits),
            "audits_rejected": sum("reject" in audit["outcome"] for audit in self._audits),
            "last_audit": self._audits[-1] if self._audits else None,
        }

    def _new_trace_rows(self, iteration):
        """Audits the driver has appended to csa_trace.jsonl since the last call."""
        try:
            if os.path.getsize(self._trace_path) <= self._trace_offset:
                return []
            with open(self._trace_path, "rb") as f:
                f.seek(self._trace_offset)
                tail = f.read()
        except OSError:  # no trace: CSA is off, or has not audited yet
            return []
        tail = tail[:tail.rfind(b"\n") + 1]  # a half-written line waits for the next call
        self._trace_offset += len(tail)
        rows = []
        for line in tail.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            # The driver only appends, so a later iteration was left by an earlier run in this folder.
            if row.get("outcome") and row.get("iter", iteration + 1) <= iteration:
                rows.append(row)
        return rows

    def _untraced_rows(self, iteration, hist):
        """Stand-in trace rows for a run without a trace: every band that gained Gaussians."""
        grown = max(0, sum(hist) - sum(self._last_hist))
        rows = []
        for band in range(1, len(hist)):
            before = sum(self._last_hist[band:])
            # shortcut: clones inherit their level, so growth in the same step can hide a smaller promotion; write a trace to tell them apart
            gained = sum(hist[band:]) - before - min(grown, before)
            if gained > 0:
                rows.append({"iter": iteration, "outcome": "untraced", "target_band": band, "promoted_now": gained})
        return rows

    @torch.no_grad()
    def on_iteration(self, iteration, total_iterations, loss_val, ema_loss_val, elapsed_sec, gaussians, sh_driver=None):
        if self._httpd is None:
            return
        now = time.monotonic()
        n = int(gaussians._xyz.shape[0])
        is_4d = getattr(gaussians, "gaussian_dim", 3) == 4
        max_rows = int(gaussians.get_max_sh_channels - 1)
        chain_tuple = _chain_for(max_rows, is_4d) if max_rows > 0 else ()

        if self._rate_iter is None:
            self._rate_iter, self._rate_ts = iteration, now
        dt_rate = now - self._rate_ts
        if dt_rate >= 0.5:
            inst_rate = (iteration - self._rate_iter) / dt_rate
            self._iter_per_sec = inst_rate if self._iter_per_sec <= 0 else 0.7 * self._iter_per_sec + 0.3 * inst_rate
            self._rate_iter = iteration
            self._rate_ts = now

        rows = self._new_trace_rows(iteration)
        untraced = not (rows or self._audits) and getattr(gaussians, "csa_levels", None) is not None
        version = getattr(getattr(sh_driver, "allocator", None), "version", None)
        sample_due = iteration == 1 or iteration % 20 == 0 or iteration == total_iterations
        with self._cond:
            watching = self._watching()
            due = self._force_snapshot or (watching and (
                now - self._last_snapshot_ts >= self.interval_sec or iteration == total_iterations))

        hist, active_ratio = self._last_hist, self._status["active_ratio"]
        if sample_due or due or rows or version != self._last_version or (untraced and sh_driver is None):
            hist, active_ratio = _quick_level_stats(gaussians, chain_tuple, max_rows)
        if untraced:
            rows = self._untraced_rows(iteration, hist)
        # The only write after configure_scene, so no snapshot can absorb a promotion before it is compared.
        self._last_hist, self._last_version = hist, version

        records = [_audit_record(row, hist, chain_tuple) for row in rows]
        promoted = [record for record in records if record["promoted_now"] > 0]
        if untraced or not records:
            events = self._events + promoted
        else:
            for audit in records:
                if self._audits and audit["iter"] < self._audits[-1]["iter"]:  # an earlier run in this folder ends here
                    self._audits = [old for old in self._audits if old["iter"] < audit["iter"]]
                self._audits.append(audit)
            events = [audit for audit in self._audits if audit["promoted_now"] > 0]

        due = due or (watching and bool(promoted))
        if due:
            npz_bytes = snapshot_cps_npz(gaussians)[0]

        adj_elapsed = max(0.0, float(elapsed_sec) - self._pause_accum_sec)
        with self._cond:
            self._events = events
            if sample_due or due or promoted:
                self._history.append([int(iteration), _finite(round(float(ema_loss_val), 5)), n, round(active_ratio, 5), hist])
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
                "loss": _finite(loss_val),
                "ema_loss": _finite(ema_loss_val),
                "num_gaussians": n,
                "levels": hist,
                "active_ratio": active_ratio,
                "elapsed_sec": adj_elapsed,
                "snapshot_version": self._snapshot_version,
                "snapshot_iter": self._snapshot_iter,
                "snapshot_bytes": len(self._snapshot_bytes) if self._snapshot_bytes else 0,
                "history": self._history,
                "events": self._events,
                "csa_state": self._csa_state(iteration, sh_driver),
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

    def on_eval(self, iteration, split, psnr_val, l1_val=0.0):
        """Record one held-out ("test") or training-view ("train") evaluation."""
        if self._httpd is None:
            return
        with self._cond:
            self._evals.append({"iter": int(iteration), "split": split, "psnr": _finite(psnr_val), "l1": _finite(l1_val)})
            if split == "test":
                self._status["latest_test_psnr"] = self._evals[-1]["psnr"]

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
            if self._watching():  # close() follows, so let the open page fetch the final model first
                self._cond.wait_for(lambda: self._served_version >= self._snapshot_version, timeout=10.0)

    def close(self):
        if self._httpd is not None:
            with self._cond:
                self._paused = False
                self._cond.notify_all()
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _self_check():
    import socket
    import tempfile
    from types import SimpleNamespace
    from urllib.request import urlopen

    class _Dummy4D:
        gaussian_dim = 4
        rot_4d = True
        csa_storage = "dense"
        get_max_sh_channels = 48
        fastgs_mult = 0.5

        def __init__(self, levels):
            n = len(levels)
            self.csa_levels = torch.tensor(levels, dtype=torch.uint8)
            self._xyz = torch.randn(n, 3)
            self._features_dc = torch.randn(n, 1, 3)
            self._features_rest = torch.arange(1.0, n + 1).view(n, 1, 1).expand(n, 47, 3)
            self._opacity = torch.zeros(n, 1)
            self._scaling = torch.zeros(n, 3)
            self._rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)
            self._t = torch.linspace(0, 1, n).unsqueeze(1)
            self._scaling_t = torch.full((n, 1), -2.5)
            self._rotation_r = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)

    def scene_in(folder):
        return SimpleNamespace(model_path=folder, getTrainCameras=lambda: [SimpleNamespace(image_height=1014)])

    def request(route, data=None):
        with urlopen(f"http://127.0.0.1:{server.port}/api/live/{route}", data=data, timeout=10) as reply:
            return reply.read()

    def step(iteration, loss=0.1):
        server.on_iteration(iteration, 7000, loss, loss, 1.0, model, sh_driver=driver)
        return json.loads(request("status"))

    # Snapshot format: every Gaussian keeps exactly the rows of its level, in order.
    levels = [0, 0, 1, 2, 3, 4, 5, 0, 1, 3, 5, 2]
    model = _Dummy4D(levels)
    raw_npz, hist, ratio = snapshot_cps_npz(model)
    q_hist, q_ratio = _quick_level_stats(model, BAND_CHAIN_4D, 47)
    assert q_hist == hist == [3, 2, 2, 2, 1, 2] and abs(q_ratio - ratio) < 1e-9
    loaded = np.load(io.BytesIO(raw_npz))
    assert tuple(loaded["chain"]) == BAND_CHAIN_4D and loaded["levels"].tolist() == levels
    assert loaded["sh_packed"][:, 0].tolist() == [i + 1 for i, l in enumerate(levels) for _ in range([0, 3, 8, 15, 31, 47][l])]

    # A traced run. Only a commit or an explicit request takes a snapshot, since the interval never elapses.
    audits = [(570, 1, "commit"), (650, 2, "refine-reject"), (730, 2, "commit"), (810, 3, "commit"),
              (890, 4, "verify-reject"), (970, 4, "commit"), (1050, 5, "commit")]
    with tempfile.TemporaryDirectory() as folder, socket.create_server(("127.0.0.1", 0)) as busy:
        server = LiveViewerServer(port=busy.getsockname()[1], interval_sec=1e9)
        assert server.start() and server.port != server.requested_port  # a busy port falls back to a free one

        def log(text):
            with open(os.path.join(folder, "csa_trace.jsonl"), "a", encoding="utf-8") as f:
                f.write(text)

        with open(os.path.join(folder, "csa_event_plan.json"), "w", encoding="utf-8") as f:
            json.dump({"events": list(range(570, 1370, 80)), "count": 10}, f)
        log('{"iter": 570, "outcome": "commit", "target_band": 1, "promoted_now": 99}\n')  # left by an earlier run
        driver = SimpleNamespace(allocator=SimpleNamespace(version=0))
        model = _Dummy4D([0] * 12)
        server.configure_scene(scene_in(folder), model, 7000, sh_driver=driver)
        status = step(1)
        state = status["csa_state"]
        assert state["enabled"] and state["next_event_iter"] == 570 == status["planned_events"][0]
        assert state["audits_run"] == 0 and status["events"] == []
        assert (status["train_height"], status["tile_mult"]) == (1014, 0.5)

        accepted = []
        for done, (at, band, outcome) in enumerate(audits):
            step(at - 1)
            row = {"iter": at, "outcome": outcome, "target_band": band, "proposed_now": 9, "delta_v": 0.5}
            if outcome == "commit":
                row["promoted_now"] = 7 - band
                model.csa_levels[:7 - band] += 1
                driver.allocator.version += 1
                accepted.append(at)
            hist = torch.bincount(model.csa_levels.long(), minlength=6).tolist()
            line = json.dumps({**row, "hist": {f"d{lvl}": c for lvl, c in enumerate(hist)}}) + "\n"
            log(line[:30])
            assert step(at)["csa_state"]["audits_run"] == done  # half a line is not an audit yet
            log(line[30:])
            status = step(at)
            assert status["csa_state"]["last_audit"]["outcome"] == outcome
            assert (status["snapshot_iter"] == at) == (outcome == "commit")
            request("request_snapshot", b"")
            assert step(at + 1)["snapshot_iter"] == at + 1  # lands between the audit and the next sample
            status = step(at + 10)
            assert [event["iter"] for event in status["events"]] == accepted

        state = status["csa_state"]
        assert [(e["band_name"], e["promoted_now"], e["outcome"]) for e in status["events"]] == [
            (name, 6 - i, "commit") for i, name in enumerate(BAND_NAMES)]
        assert (state["audits_run"], state["commits_accepted"], state["audits_rejected"]) == (7, 5, 2)
        assert (state["planned_count"], state["next_event_iter"]) == (10, 1130)
        assert status["levels"] == status["history"][-1][4] == status["events"][-1]["levels"] == [6, 1, 1, 1, 1, 2]
        assert np.load(io.BytesIO(request("snapshot.npz")))["levels"].tolist() == model.csa_levels.tolist()

    # No trace and no driver: the histogram alone must catch L1 -> L2, although L0 does not change.
    with tempfile.TemporaryDirectory() as folder:
        driver = None
        model = _Dummy4D([0, 0, 0, 1, 1, 2])
        server.configure_scene(scene_in(folder), model, 7000)
        step(1)
        model.csa_levels[3] = 2
        request("request_snapshot", b"")
        event, = step(23)["events"]
        assert (event["iter"], event["target_band"], event["promoted_now"]) == (23, 2, 1)
        model = _Dummy4D(model.csa_levels.tolist() * 2)  # clones inherit their level: growth, not a promotion
        assert len(step(24)["events"]) == 1

        server.on_eval(1900, "test", 31.25, 0.02)
        server.on_eval(1900, "train", 33.5)
        status = step(1900, loss=float("nan"))
        assert status["latest_test_psnr"] == 31.25 and [e["split"] for e in status["evals"]] == ["test", "train"]
        assert status["ema_loss"] is None  # a diverged loss must not break the JSON
        server.close()
    print(f"live_viewer self-check passed: {len(raw_npz)} byte snapshot, {len(accepted)} commits and 2 rejects traced")


if __name__ == "__main__":
    _self_check()
