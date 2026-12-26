"""Wall time and sampled peak process-tree RSS and NVIDIA VRAM."""
from dataclasses import dataclass
import resource
from shutil import which
import sys
import subprocess
from threading import Event, Thread
from time import perf_counter

import psutil


@dataclass
class Measurement:
    seconds: float = 0
    peak_rss_bytes: int = 0
    rss_scope: str = "process_tree"
    peak_vram_bytes: int | None = None


class Measure:
    def __init__(self, *, gpu: bool = False):
        self.result = Measurement()
        self.process = psutil.Process()
        self.nvidia = which("nvidia-smi") if gpu else None
        self.stop = Event()

    def _sample(self):
        processes = [self.process]
        try:
            processes.extend(self.process.children(recursive=True))
        except (OSError, psutil.Error):
            self.result.rss_scope = "self_only"
        rss = 0
        for process in processes:
            try:
                rss += process.memory_info().rss
            except (OSError, psutil.Error):
                continue
        if rss == 0:
            self.result.rss_scope = "self_lifetime_high_water"
            units = 1 if sys.platform == "darwin" else 1024
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units
        self.result.peak_rss_bytes = max(rss, self.result.peak_rss_bytes)
        if self.nvidia:
            try:
                output = subprocess.check_output(
                    [self.nvidia, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    timeout=2, stderr=subprocess.DEVNULL, text=True,
                )
                pids = {process.pid for process in processes}
                vram = 0
                for line in output.splitlines():
                    pid, mib = line.split(",")
                    if int(pid) in pids:
                        vram += int(mib) * 1024**2
                self.result.peak_vram_bytes = max(vram, self.result.peak_vram_bytes or 0)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass

    def _poll(self):
        while not self.stop.is_set():
            self._sample()
            self.stop.wait(0.05 if not self.nvidia else 0.2)

    def __enter__(self):
        self.worker = Thread(target=self._poll, daemon=True)
        self.start = perf_counter()
        self.worker.start()
        return self.result

    def __exit__(self, *exc):
        self.result.seconds = perf_counter() - self.start
        self.stop.set()
        self.worker.join()
        if self.result.peak_rss_bytes == 0:
            self._sample()
