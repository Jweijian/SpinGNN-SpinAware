"""Cross-platform installer & end-to-end health verifier for SpinGNN V1-SpinAware + ase_spin_tool.

Usage
-----
1. Full editable installation (recommended after installing PyTorch in a Python 3.10-3.12 env):
       python scripts/install_all.py

2. Install PyTorch from a specific wheel index first (e.g. CUDA 12.8 or CUDA 12.4) if missing:
       python scripts/install_all.py --torch-index-url https://download.pytorch.org/whl/cu128

3. Run post-install verification only (without reinstalling packages):
       python scripts/install_all.py --verify-only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]

PYPI_REQUIREMENTS = [
    "numpy>=1.24,<2.0",
    "scipy>=1.10",
    "sympy>=1.12",
    "packaging>=23.0",
    "PyYAML>=6.0",
    "tqdm>=4.64",
    "pandas>=2.0",
    "matplotlib>=3.7",
    "opt_einsum>=3.3",
    "opt-einsum-fx>=0.1.4",
    "torch-ema>=0.3",
    "torch-runstats>=0.2.0",
    "ase>=3.23",
    "spglib>=2.3",
    "seekpath>=2.1",
    "phonopy>=2.20",
    "symfc>=1.4",
    "hiPhive>=1.4",
    "numba>=0.58",
    "pytest>=7.4",
    "ipykernel>=6.25",
    "jupyter_client>=8.0",
]

# Topological order of local SpinGNN V1-SpinAware + ASE toolkit packages
LOCAL_PACKAGES = [
    ("e3nn (0.5.0+spin / T-e3nn)", REPO_ROOT / "source" / "third_party" / "T-e3nn"),
    ("nequip (0.5.6+spin)", REPO_ROOT / "source" / "src" / "core"),
    ("mir-allegro (0.2.0+spin)", REPO_ROOT / "source" / "src" / "models"),
    ("spingnn2 (2.0.0)", REPO_ROOT / "source"),
    ("ase-spin-tool (1.0.0)", REPO_ROOT),
]


def run_cmd(cmd: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print(f"\n>>> {' '.join(str(x) for x in cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def ensure_pytorch(torch_index_url: str | None) -> None:
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__, 'cuda=' + str(torch.cuda.is_available()))"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        print(f"[OK] Detected existing PyTorch: {probe.stdout.strip()}", flush=True)
        return
    print("[INFO] PyTorch not detected in current environment; installing PyTorch...", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "torch>=2.4,<3.0"]
    if torch_index_url:
        cmd.extend(["--index-url", torch_index_url])
    run_cmd(cmd)


def verify_installation() -> None:
    print("\n=== Running End-to-End SpinGNN V1-SpinAware + ase_spin_tool Verification ===", flush=True)
    verify_code = r"""
import json
from pathlib import Path
import numpy as np
import torch
import e3nn
import nequip
import allegro
import spingnn2
import ase_spin_tool
from ase_spin_tool import SpinAwarePredictor

repo = Path.cwd().resolve()
assert "+spin" in e3nn.__version__, f"Expected e3nn 0.5.0+spin (T-e3nn), got {e3nn.__version__!r}"

bcc_file = repo / "examples" / "structures" / "Fe-BCC-mp-13.vasp"
deployed_model = repo / "models" / "Fe_8892_spin_length_node_deployed.pth"
ckpt_model = repo / "models" / "best_model.pth"

if deployed_model.is_file() or ckpt_model.is_file():
    pred = SpinAwarePredictor()
else:
    pred = SpinAwarePredictor(config_path=repo / "config.yaml", allow_untrained_config=True)

res_hi = pred.predict(bcc_file, magmoms=[2.23, 2.23], compute_longitudinal_grad=True)
res_lo = pred.predict(bcc_file, magmoms=[1.20, 1.20], compute_longitudinal_grad=True)
assert abs(res_hi.energy_eV - res_lo.energy_eV) > 1e-4, "Spin-length response check failed!"
assert res_hi.dE_dspin_length_eV_per_muB is not None

report = {
    "status": "PASSED",
    "python": f"{torch.sys.version_info.major}.{torch.sys.version_info.minor}.{torch.sys.version_info.micro}",
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_used": pred.device,
    "e3nn": e3nn.__version__,
    "nequip": getattr(nequip, "__version__", "0.5.6+spin"),
    "allegro": getattr(allegro, "__version__", "0.2.0+spin"),
    "spingnn2": getattr(spingnn2, "__version__", "2.0.0"),
    "spin_length_as_node": pred.spin_length_as_node,
    "bcc_fm_2.23muB_E_per_atom_eV": round(res_hi.energy_per_atom_eV, 6),
    "bcc_fm_1.20muB_E_per_atom_eV": round(res_lo.energy_per_atom_eV, 6),
}
print(json.dumps(report, indent=2))
"""
    run_cmd([sys.executable, "-c", verify_code], cwd=REPO_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Install and verify SpinGNN V1-SpinAware + ase_spin_tool.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run the end-to-end import and SpinAwarePredictor health check.",
    )
    parser.add_argument(
        "--no-editable",
        action="store_true",
        help="Install local packages as standard copies instead of editable (-e) mode.",
    )
    parser.add_argument(
        "--no-kernel",
        action="store_true",
        help="Skip registering the `spingnn_v1` Jupyter kernel.",
    )
    parser.add_argument(
        "--torch-index-url",
        type=str,
        default=None,
        help="Optional PyTorch wheel index URL if torch is not yet installed (e.g. https://download.pytorch.org/whl/cu128).",
    )
    args = parser.parse_args()

    if sys.version_info < (3, 9):
        raise RuntimeError(f"Python >= 3.9 is required (Python 3.10 recommended); got {sys.version}")

    if not args.verify_only:
        ensure_pytorch(args.torch_index_url)

        print("\n=== Step 1/3: Installing scientific & runtime dependencies from PyPI ===", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        run_cmd([sys.executable, "-m", "pip", "install", *PYPI_REQUIREMENTS])

        print("\n=== Step 2/3: Installing bundled SpinGNN V1-SpinAware & ase_spin_tool packages ===", flush=True)
        for label, pkg_dir in LOCAL_PACKAGES:
            if not pkg_dir.is_dir():
                raise FileNotFoundError(f"Missing expected package directory for {label}: {pkg_dir}")
            print(f"[Installing] {label} from {pkg_dir.relative_to(REPO_ROOT) if pkg_dir != REPO_ROOT else '.'}", flush=True)
            cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps"]
            if not args.no_editable:
                cmd.append("-e")
            cmd.append(str(pkg_dir))
            run_cmd(cmd)

        if not args.no_kernel:
            print("\n=== Step 3/3: Registering Jupyter Kernel `spingnn_v1` ===", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ipykernel",
                    "install",
                    "--user",
                    "--name",
                    "spingnn_v1",
                    "--display-name",
                    "Python (SpinGNN_V1)",
                ],
                cwd=str(REPO_ROOT),
                check=False,
            )

    verify_installation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
