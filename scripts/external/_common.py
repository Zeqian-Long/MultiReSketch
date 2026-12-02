"""Shared helpers for the external-baseline inference scripts (scripts/external/run_*.py).

Input handling: `--inputs` is either
  * a directory  -> images matching `--pattern` (default "*.png,*.jpg,*.jpeg"), optionally recursive;
  * a .txt file  -> one image path per line (blank lines and lines starting with '#' ignored);
  * a .csv file  -> column `image_path` (rows filtered by `--split` if a `split` column exists).
Relative paths inside a list are resolved against the current directory first, then the repo root.
Output name = input file stem + ".png" (stems must be unique; duplicates raise an error).
"""
import argparse
import csv
import glob
import os
import sys
import time

# never write __pycache__ into the (read-only) third_party clones we import from
sys.dont_write_bytecode = True

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY = os.path.join(REPO_ROOT, "third_party")


def add_common_args(ap):
    ap.add_argument("--inputs", required=True,
                    help="directory of images, .txt list of image paths, or .csv with an image_path column")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"],
                    help="falls back to cpu if CUDA is unavailable")
    ap.add_argument("--pattern", default="*.png,*.jpg,*.jpeg",
                    help="comma-separated glob(s) used when --inputs is a directory")
    ap.add_argument("--recursive", action="store_true", help="search the input directory recursively")
    ap.add_argument("--split", default="test", help="split filter when --inputs is a .csv manifest")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N images (0 = all)")
    ap.add_argument("--skip_existing", action="store_true", help="skip images whose output already exists")
    return ap


def _resolve(p, base_dirs):
    p = p.strip().strip('"')
    if os.path.isabs(p):
        return p
    for b in base_dirs:
        cand = os.path.join(b, p)
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(base_dirs[0], p))


def list_inputs(args):
    src = args.inputs
    bases = [os.getcwd(), REPO_ROOT]
    if os.path.isdir(src):
        files = []
        for pat in args.pattern.split(","):
            pat = pat.strip()
            if args.recursive:
                files += glob.glob(os.path.join(src, "**", pat), recursive=True)
            else:
                files += glob.glob(os.path.join(src, pat))
        files = sorted(set(os.path.abspath(f) for f in files))
    elif src.lower().endswith(".csv"):
        with open(src, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and "split" in rows[0] and args.split:
            rows = [r for r in rows if r["split"] == args.split]
        files = [_resolve(r["image_path"], bases) for r in rows]
    else:
        with open(src, encoding="utf-8") as f:
            files = [_resolve(l, bases) for l in f if l.strip() and not l.strip().startswith("#")]
    if args.limit:
        files = files[:args.limit]
    stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    dup = {s for s in stems if stems.count(s) > 1}
    if dup:
        raise SystemExit(f"duplicate file stems would overwrite each other: {sorted(dup)[:5]}")
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise SystemExit(f"{len(missing)} input files not found, e.g. {missing[:3]}")
    if not files:
        raise SystemExit(f"no input images found in {src}")
    return files


def pick_device(name):
    import torch
    if name == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, using CPU", file=sys.stderr)
        name = "cpu"
    return torch.device(name)


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


class Timer:
    """Per-image timing + peak GPU memory summary printed at the end."""

    def __init__(self, device):
        self.device = device
        self.times = []
        if device.type == "cuda":
            import torch
            torch.cuda.reset_peak_memory_stats()

    def add(self, dt):
        self.times.append(dt)

    def summary(self):
        import torch
        n = len(self.times)
        if n == 0:
            return "no images processed"
        # first image includes warm-up; report mean over the rest when possible
        rest = self.times[1:] if n > 1 else self.times
        s = f"{n} images, mean {sum(rest) / len(rest):.3f} s/img (excl. first), first {self.times[0]:.3f} s"
        if self.device.type == "cuda":
            s += f", peak GPU mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (allocated)"
        rss = peak_rss_mib()
        if rss:
            s += f", peak RAM {rss:.0f} MiB"
        return s


def peak_rss_mib():
    """Peak resident memory of this process in MiB (Windows: PeakWorkingSetSize; Unix: ru_maxrss)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2**20
            return None
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return None


now = time.perf_counter
