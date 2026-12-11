"""Run CalculiX (ccx 2.17, WSL Ubuntu-22.04) on a deck and read back the eigenfrequencies."""
from __future__ import annotations
import re, subprocess, time
from pathlib import Path
import numpy as np

DISTRO = "Ubuntu-22.04"


def _wsl_path(p: Path) -> str:
    p = p.resolve()
    return f"/mnt/{p.drive[0].lower()}" + p.as_posix()[2:]


# Local CPU budget: this machine has 32 logical cores and the user caps the whole job family at 50%.
# One ccx run uses THREADS cores; never run more than MAX_PARALLEL runs at once (THREADS * MAX_PARALLEL <= 8).
THREADS = 2
MAX_PARALLEL = 4


def run_ccx(inp: Path, threads: int = THREADS, timeout: int = 1800):
    """Runs ``ccx <job>`` in the deck's folder at lowest priority; returns (wall_seconds, stdout tail)."""
    inp = Path(inp)
    job = inp.with_suffix("").name
    threads = min(int(threads), 4)
    cmd = (f"cd '{_wsl_path(inp.parent)}' && OMP_NUM_THREADS={threads} OPENBLAS_NUM_THREADS=1 "
           f"nice -n 19 ccx {job}")
    t0 = time.perf_counter()
    r = subprocess.run(["wsl.exe", "-d", DISTRO, "--exec", "bash", "-c", cmd], capture_output=True,
                       text=True, timeout=timeout)
    return time.perf_counter() - t0, (r.stdout + r.stderr)[-600:]


def read_frequencies(dat: Path):
    """Eigenfrequencies [Hz] from the ``.dat`` eigenvalue table."""
    txt = Path(dat).read_text()
    k = txt.find("E I G E N V A L U E")
    if k < 0:
        raise RuntimeError("no eigenvalue table in " + str(dat))
    f = []
    for ln in txt[k:].splitlines()[1:]:
        m = re.match(r"\s*(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)", ln)
        if m:
            f.append(float(m.group(4)))
        elif f and ln.strip():          # first text line after the table: stop (participation tables follow)
            break
    return np.array(f)
