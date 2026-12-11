"""Convergence in the number of azimuthal modes M of a nonlinear run (e.g. examples/hosing.in): per-slice centroid
x_c(xi), sigma_x, sigma_y of the driver at the output steps, compared with the run of the largest M.
usage: python check_mscan.py beam_name dir_1 dir_2 ... (the last directory is the reference, e.g. the largest M)
Prints for every output step: max |x_c|, the L2 difference of x_c(xi) to the reference (relative to the reference),
and the max relative difference of sigma_x, sigma_y (over slices with >= 2 % of the peak charge)."""
import sys
import os
import glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import read_slices

name, dirs = sys.argv[1], sys.argv[2:]
ref = dirs[-1]
steps = sorted(int(f[-10:-4]) for f in glob.glob(f"{ref}/slices_{name}_*.txt"))
print(f"reference: {os.path.basename(ref)}")
print("   step  run            max|x_c|   L2(x_c - x_c,ref)/L2(x_c,ref)   max |sigma_x/ref - 1|   max |sigma_y/ref - 1|")
for st in steps:
    R = read_slices(f"{ref}/slices_{name}_{st:06d}.txt")
    good = np.abs(R["charge"]) >= 0.02 * np.abs(R["charge"]).max()
    for d in dirs:
        fn = f"{d}/slices_{name}_{st:06d}.txt"
        if not os.path.exists(fn):
            continue
        A = read_slices(fn)
        if len(A["xi"]) != len(R["xi"]):
            print(f"   {st:5d}  {os.path.basename(d):12s}  (different slice bins)")
            continue
        e = np.sqrt(((A["x_mean"] - R["x_mean"])[good] ** 2).sum() / max((R["x_mean"][good] ** 2).sum(), 1e-300))
        ex = np.abs(A["sigma_x"][good] / R["sigma_x"][good] - 1).max()
        ey = np.abs(A["sigma_y"][good] / R["sigma_y"][good] - 1).max()
        print(f"   {st:5d}  {os.path.basename(d):12s}  {np.abs(A['x_mean'][good]).max():.4f}     {e:.3e}"
              f"                     {ex:.3e}               {ey:.3e}")
