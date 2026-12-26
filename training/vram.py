"""VRAM watchdog and external ABORT flag handling (exit code 78)."""

import os
import sys

import torch


class VramWatchdog:
    """Monitor physical board VRAM and <model_path>/ABORT so runs save before sysmem spill."""

    def __init__(self, model_path, abort_gb):
        """Clear any stale ABORT flag and initialize NVML (with cudaMemGetInfo fallback)."""
        self.model_path = model_path
        self.abort_gb = float(abort_gb)
        self.pynvml = None
        self.nvml_handle = None

        # ponytail: NVML index 0 — single-GPU boxes only; map through
        # CUDA_VISIBLE_DEVICES if this ever runs multi-GPU.
        # A flag left by a previous run's sentinel would abort this one at the
        # first check; the sentinel watching THIS run needs two consecutive
        # high samples, so it cannot have written one yet.
        stale_flag = os.path.join(self.model_path, "ABORT")
        if os.path.exists(stale_flag):
            os.remove(stale_flag)
            print(f"[VRAM watchdog] cleared stale abort flag {stale_flag}")
        try:
            import pynvml
            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            # Measured under WSL: this reading tracks roughly half the board
            # (11.8 GB in-process against 23.4 GB from nvidia-smi outside), so it
            # is logged for diagnosis but scripts/vram_sentinel.sh is what
            # actually stops a run.
            print(f"[VRAM watchdog] NVML active, abort line "
                  f"{self.abort_gb} GB, board currently "
                  f"{pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle).used / (1 << 30):.2f} GB")
        except Exception as exc:
            print(f"[VRAM watchdog] NVML unavailable ({exc}); "
                  f"falling back to cudaMemGetInfo (unreliable under WSL)")
            self.nvml_handle = None

    def used_bytes(self):
        """Physical board usage. Under WSL cudaMemGetInfo reports a virtualized local view, so prefer NVML."""
        if self.nvml_handle is not None:
            return self.pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle).used
        free_b, total_b = torch.cuda.mem_get_info()
        return total_b - free_b

    def log_usage(self, iteration, num_points, used_b=None):
        """Print the 1000-iteration VRAM and point-count diagnostic line."""
        used_b = self.used_bytes() if used_b is None else used_b
        # allocated vs reserved separates real growth from
        # caching-allocator fragmentation, which the board sees
        # but this process's own query does not.
        print(f"[VRAM watchdog] in-process reading "
              f"{used_b / (1 << 30):.2f} GB at {iteration} "
              f"(torch allocated "
              f"{torch.cuda.memory_allocated() / (1 << 30):.2f} GB, "
              f"reserved "
              f"{torch.cuda.memory_reserved() / (1 << 30):.2f} GB, "
              f"points {num_points})")

    def should_abort(self, used_b=None):
        """Return (abort, flagged, used_b) for the current memory reading and ABORT flag."""
        used_b = self.used_bytes() if used_b is None else used_b
        flagged = os.path.exists(os.path.join(self.model_path, "ABORT"))
        return (flagged or used_b > self.abort_gb * (1 << 30)), flagged, used_b

    def abort_if_over(self, iteration, on_abort, used_b=None, where=""):
        """Save via ``on_abort(iteration)`` and exit 78 rather than let the driver spill to system RAM.

        A sentinel outside this process (scripts/vram_sentinel.sh, or a user
        touching <model_path>/ABORT) can request the same graceful stop;
        in-process readings have not been trustworthy under WSL at saturation.
        """
        abort, flagged, used_b = self.should_abort(used_b)
        if not abort:
            return
        print(f"\n[VRAM-ABORT] "
              f"{'sentinel flag' if flagged else 'device memory'} "
              f"{used_b / (1 << 30):.2f} GB (line {self.abort_gb} GB) "
              f"at iteration {iteration}{where}; saving model and exiting")
        on_abort(iteration)
        sys.exit(78)
