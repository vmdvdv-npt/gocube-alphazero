"""Opt-in fail-closed temperature protection for a single-GPU offline learner."""
from pathlib import Path
import shutil
import subprocess
import time


class ThermalInterruption(RuntimeError):
    def __init__(self, *, limit, trip, measured, reason):
        self.evidence = {"limit_c": limit, "trip_c": trip, "temperature_c": measured, "reason": reason}
        super().__init__(reason)


def sample_gpu_temperature():
    program = shutil.which("nvidia-smi")
    if program is None:
        fallback = Path("/usr/lib/wsl/lib/nvidia-smi")
        if fallback.is_file():
            program = str(fallback)
    if program is None:
        raise ValueError("nvidia-smi unavailable")
    temperatures = subprocess.check_output(
        [program, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=1.0,
    ).splitlines()
    if len(temperatures) != 1:
        raise ValueError("offline temperature protection requires exactly one reported GPU")
    return int(temperatures[0])


class GpuThermalGuard:
    """Reject further compute admissions at the observed temperature ceiling.

    The learner calls this before updates and validation forwards. No system
    settings are changed and no GPU work is issued after a failed admission.
    An already-running kernel may finish before the next sample.
    """
    def __init__(self, limit, *, clock=time.monotonic, sample=sample_gpu_temperature):
        self.limit = limit
        self.trip = limit
        self._clock = clock
        self._sample = sample
        self._next = float("-inf")

    def check(self):
        if self._clock() < self._next:
            return
        try:
            temperature = self._sample()
            if type(temperature) is not int or not 0 <= temperature <= 120:
                raise ValueError("invalid GPU temperature")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ThermalInterruption(limit=self.limit, trip=self.trip, measured=None,
                                      reason=f"GPU temperature telemetry unavailable: {exc}") from exc
        if temperature >= self.trip:
            raise ThermalInterruption(limit=self.limit, trip=self.trip, measured=temperature,
                                      reason=f"GPU {temperature}°C reached temperature limit {self.limit}°C")
        self._next = self._clock() + .5
