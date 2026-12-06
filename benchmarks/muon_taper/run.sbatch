#!/bin/bash
# The whole benchmark on one node (24 cores; about 15 minutes). Needs python3 with numpy, scipy, matplotlib.
#   sbatch run.sbatch            (from benchmarks/muon_taper; QUARZ=<path to quarz> if not ../../build/quarz)
#SBATCH -c 24
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x.out
export OMP_PROC_BIND=false OMP_NUM_THREADS=8
B=$(pwd); QUARZ=${QUARZ:-$B/../../build/quarz}

# 1. linear wake, witness nine plasma periods behind the driver: four decks, four runs, figure
mkdir -p linear && cd linear
python3 $B/taper.py linear . || exit 1
for n in zstep shifted naive uniform; do OMP_NUM_THREADS=6 $QUARZ lin_$n.in > log_$n.txt 2>&1 & done; wait
python3 $B/taper.py plot-linear .
cd $B

# 2. static wakes of the 2023 driver for a list of densities (one quasi-static solve each)
mkdir -p scan
for nu in 1 0.8 0.65 0.5 0.4 0.3 0.22 0.16 0.12 0.09 0.065 0.045 0.03 0.02; do
  xm=$(python3 -c "print('%.2f' % (-(3 + 7.5 / $nu**0.5)))")       # the box holds the first bucket
  $QUARZ bubble_static.in xi.min=$xm plasma.z_table=0:$nu output.dir=scan/nu_$nu > scan/log_$nu.txt 2>&1
done

# 3. 2023 parameters: taper from the scan, three runs, figure
mkdir -p bubble && cd bubble
python3 $B/taper.py design $B/scan . || exit 1
for n in taper naive uniform; do $QUARZ mu_$n.in > log_$n.txt 2>&1 & done; wait
python3 $B/taper.py plot-bubble .
