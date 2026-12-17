"""Zorg voor een CUDA-build van torch wanneer er een NVIDIA-GPU aanwezig is.

Wordt aangeroepen door scripts/run_common.bat en scripts/run_common.sh voordat
requirements.txt wordt geinstalleerd. Zo komt er direct een CUDA-build in de
venv en installeert de requirements-stap geen CPU-variant meer. Op machines
zonder NVIDIA-GPU doet dit script niets. De torch-check en de pip-installatie
draaien in subprocessen, zodat een al geladen CPU-build het vervangen van de
DLL's niet blokkeert.

Omgevingsvariabelen:
    DUPLO_SKIP_CUDA_TORCH=1     sla de automatische installatie over
    DUPLO_TORCH_INDEX_URL=...   gebruik een andere PyTorch-wheelindex
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

DEFAULT_CUDA_INDEX = "https://download.pytorch.org/whl/cu130"

# (minimale driver-CUDA-versie, PyTorch-index). De NVIDIA-driver moet de
# CUDA-runtime van de wheel ondersteunen; kies dus de nieuwste die past.
CUDA_INDEX_BY_VERSION = (
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
)

_TORCH_PROBE = (
    "import torch\n"
    "print(torch.__version__)\n"
    "print(torch.version.cuda or '')\n"
    "print('1' if torch.cuda.is_available() else '0')\n"
)


def _run(command, timeout=60):
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def nvidia_gpu_present() -> bool:
    """True als nvidia-smi minstens een NVIDIA-GPU opsomt."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    result = _run([exe, "-L"], timeout=30)
    return bool(
        result and result.returncode == 0 and result.stdout.strip())


def driver_cuda_version() -> tuple[int, int] | None:
    """Door de NVIDIA-driver ondersteunde CUDA-versie uit nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    result = _run([exe], timeout=60)
    if result is None or result.returncode != 0:
        return None
    match = re.search(
        r"CUDA(?:\s+[A-Z]+)?\s+Version:\s*(\d+)\.(\d+)", result.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def select_index_url(
        cuda_version: tuple[int, int] | None = None) -> str:
    """Kies de PyTorch-index; lege string als de driver te oud is."""
    override = os.environ.get("DUPLO_TORCH_INDEX_URL", "").strip()
    if override:
        return override.rstrip("/")
    if cuda_version is None:
        return DEFAULT_CUDA_INDEX
    for minimum, tag in CUDA_INDEX_BY_VERSION:
        if cuda_version >= minimum:
            return f"https://download.pytorch.org/whl/{tag}"
    return ""


def probe_torch() -> tuple[str, str, bool] | None:
    """(versie, CUDA-versie, cuda.is_available()) of None zonder torch."""
    result = _run([sys.executable, "-c", _TORCH_PROBE], timeout=180)
    if result is None or result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) < 3:
        return None
    version, cuda, available = lines[-3:]
    return version, cuda, available == "1"


def _version_tuple(text: str) -> tuple[int, int] | None:
    match = re.match(r"\s*(\d+)\.(\d+)", text or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def install_cuda_torch(index_url: str, replace: bool = False) -> bool:
    """Installeer torch/torchvision van de PyTorch-index; stream pip-output.

    Met `replace=True` wordt een bestaande (CPU-)build eerst verwijderd. Dat
    is nodig omdat pip een geinstalleerde `2.14.1` niet altijd vervangt door
    `2.14.1+cu130`, ook al is de CUDA-wheel inhoudelijk een andere build.
    """
    try:
        if replace:
            print("  Bestaande torch/torchvision verwijderen...")
            if subprocess.call([
                sys.executable, "-m", "pip", "uninstall", "-y",
                "torch", "torchvision",
            ]) != 0:
                print(
                    "ERROR: verwijderen van de bestaande torch-build is "
                    "mislukt.", file=sys.stderr)
                return False
        return subprocess.call([
            sys.executable, "-m", "pip", "install", "-U", "torch",
            "torchvision", "--disable-pip-version-check",
            "--index-url", index_url,
        ]) == 0
    except OSError as exc:
        print(f"ERROR: pip kon niet worden gestart ({exc}).", file=sys.stderr)
        return False


def main() -> int:
    skip = os.environ.get("DUPLO_SKIP_CUDA_TORCH", "").strip().lower()
    if skip not in ("", "0", "false", "no"):
        print("CUDA-torch installatie overgeslagen (DUPLO_SKIP_CUDA_TORCH).")
        return 0
    if not nvidia_gpu_present():
        return 0

    info = probe_torch()
    if info and info[1] and info[2]:
        print(f"CUDA-torch OK: torch {info[0]} (CUDA {info[1]}).")
        return 0

    version = driver_cuda_version()
    if info and info[1]:
        torch_cuda = _version_tuple(info[1])
        if version is None or (torch_cuda and torch_cuda <= version):
            print(
                f"Waarschuwing: torch {info[0]} is een CUDA-build, maar "
                "torch.cuda.is_available() is false. Controleer de "
                "NVIDIA-driver met 'nvidia-smi' en of de GPU zichtbaar is "
                "(CUDA_VISIBLE_DEVICES), of gebruik --device cpu.",
                file=sys.stderr,
            )
            return 0

    state = (
        "torch ontbreekt" if info is None
        else f"torch {info[0]} zonder werkende CUDA")
    index_url = select_index_url(version)
    if not index_url:
        print(
            "Waarschuwing: NVIDIA-GPU gevonden, maar de NVIDIA-driver "
            f"ondersteunt alleen CUDA {version[0]}.{version[1]}; PyTorch "
            "vereist minimaal CUDA 12.1. Werk de driver bij.",
            file=sys.stderr,
        )
        return 0

    print(f"NVIDIA-GPU gevonden ({state}); CUDA-build van torch installeren...")
    print(f"  pip index: {index_url}")
    print("  Dit kan enkele minuten duren (~2 GB).")
    if not install_cuda_torch(index_url, replace=info is not None):
        print("ERROR: installeren van CUDA-torch is mislukt.", file=sys.stderr)
        return 1

    info = probe_torch()
    if info and info[1] and info[2]:
        print(f"CUDA-torch geinstalleerd: torch {info[0]} (CUDA {info[1]}).")
        return 0
    print(
        "Waarschuwing: CUDA-torch is geinstalleerd, maar "
        "torch.cuda.is_available() is false. Controleer de NVIDIA-driver "
        "met 'nvidia-smi' of gebruik --device cpu.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
