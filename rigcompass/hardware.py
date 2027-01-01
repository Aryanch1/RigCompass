"""Hardware detection and simulation for RigCompass."""
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class Hardware:
    ram_gb: float
    vram_gb: float = 0.0
    cpu_cores: int = 4
    cpu_name: str = "unknown cpu"
    gpu_name: str = ""
    system: str = ""
    disk_free_gb: float = 0.0
    unified_memory: bool = False

    @property
    def usable_ram_gb(self):
        # Keep room for the operating system and the app around the model.
        return round(self.ram_gb * 0.82, 2)

    @property
    def usable_vram_gb(self):
        return round(self.vram_gb * 0.92, 2)

    def to_dict(self):
        data = asdict(self)
        data["usable_ram_gb"] = self.usable_ram_gb
        data["usable_vram_gb"] = self.usable_vram_gb
        return data


def _ram_gb():
    # Linux first, then POSIX sysconf, then a safe planning default.
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024 / 1024, 1)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * page_size / (1024 ** 3), 1)
    except (ValueError, OSError, AttributeError):
        return 8.0


def _gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "", 0.0
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "", 0.0
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not lines:
        return "", 0.0
    name, _, mem = lines[0].rpartition(",")
    try:
        vram = round(float(mem.strip()) / 1024, 1)
    except ValueError:
        vram = 0.0
    if len(lines) > 1:
        name = name.strip() + " x%d" % len(lines)
    return name.strip(), vram


def detect_hardware():
    gpu_name, vram = _gpu()
    system = platform.system() or "unknown"
    machine = platform.machine() or ""
    unified = system == "Darwin" and machine in ("arm64", "aarch64")
    try:
        disk_free = round(shutil.disk_usage(os.getcwd()).free / (1024 ** 3), 1)
    except OSError:
        disk_free = 0.0
    return Hardware(
        ram_gb=_ram_gb(),
        vram_gb=vram,
        cpu_cores=os.cpu_count() or 4,
        cpu_name=platform.processor() or machine or "unknown cpu",
        gpu_name=gpu_name,
        system=(system + " " + machine).strip(),
        disk_free_gb=disk_free,
        unified_memory=unified,
    )


def simulate(ram_gb=None, vram_gb=None, cpu_cores=None, base=None):
    """Return hardware with caller overrides applied. Detection is the base."""
    hw = base or detect_hardware()
    return Hardware(
        ram_gb=float(ram_gb) if ram_gb else hw.ram_gb,
        vram_gb=float(vram_gb) if vram_gb is not None else hw.vram_gb,
        cpu_cores=int(cpu_cores) if cpu_cores else hw.cpu_cores,
        cpu_name=hw.cpu_name,
        gpu_name=hw.gpu_name or ("simulated gpu" if vram_gb else ""),
        system=hw.system,
        disk_free_gb=hw.disk_free_gb,
        unified_memory=hw.unified_memory,
    )
