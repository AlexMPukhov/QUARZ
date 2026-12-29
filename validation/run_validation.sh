#!/bin/bash
# Validation suite of QUARZ (results quoted in README §7).
#
# usage: cd validation && ./run_validation.sh [options] [sections]
#   sections   numbers 1..45 (default: all)
#   -q         quick mode: reduced sizes, ~2-3 min on 2 cores (regression test after code changes)
#   -j N       run N sections in parallel (OpenMP threads are split between them)
#   -c         compare with the stored reference (reference_full.txt / reference_quick.txt):
#              PASS/FAIL per section, exit code 1 on failure
#   -x PATH    executable (default ../build/quarz)
#   -u         update the stored reference with this run (after checking the results!)
# needs python3 + numpy + scipy (+ openpmd_api for section 10, mpirun for 9)
set -u
cd "$(dirname "$0")"
QS=../build/quarz; QUICK=0; JOBS=1; CMP=0; UPD=0
while getopts "qj:cx:u" o; do case $o in q) QUICK=1;; j) JOBS=$OPTARG;; c) CMP=1;; x) QS=$OPTARG;; u) UPD=1;; *) exit 2;; esac; done
shift $((OPTIND-1))
SECTIONS=${*:-$(seq 1 45)}
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
NCORES=$(nproc); export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(( NCORES / JOBS > 0 ? NCORES / JOBS : 1 ))}
MPIRUN=""; if command -v mpirun > /dev/null 2>&1; then MPIRUN="mpirun --oversubscribe -np"; [ "$(id -u)" = "0" ] && MPIRUN="mpirun --allow-run-as-root --oversubscribe -np"; fi
# q FULL QUICK: choose a value by mode
q() { if [ "$QUICK" = 1 ]; then echo "$2"; else echo "$1"; fi; }

sec1() {
    echo "== 1. linear wake vs Green's function (n_b = 0.001) =="
    $QS linear.in driver.n0=0.001 output.dir=out_lin_u > /dev/null
    python3 check_linear.py out_lin_u "uniform dr=0.01         " 0.001 2>/dev/null
    $QS linear.in driver.n0=0.001 output.dir=out_lin_s grid.type=regions "grid.regions=0.3:0.002 2:0.02 8:0.05" \
        grid.max_ratio=1.05 > /dev/null
    python3 check_linear.py out_lin_s "stretched 0.002 -> 0.05 " 0.001 2>/dev/null
}

sec2() {
    echo "== 2. blowout: resolution study =="
    run() { name=$1; shift; $QS blowout.in output.dir=out_b_$name xi.min=-10 "$@" > /dev/null; python3 bsum.py out_b_$name $name; }
    run uniform_dr0.01_dxi0.01
    if [ "$QUICK" = 0 ]; then
        run uniform_dr0.005_dxi0.005 grid.dr=0.005 xi.step=0.005
        run uniform_dr0.0025_dxi0.0025 grid.dr=0.0025 xi.step=0.0025
    fi
    run stretched_dxi0.005 xi.step=0.005 grid.type=regions "grid.regions=0.5:0.0025 2.5:0.01 8:0.05" grid.max_ratio=1.05
    run stretched_dxi0.005_PCR xi.step=0.005 grid.type=regions "grid.regions=0.5:0.0025 2.5:0.01 8:0.05" \
        grid.max_ratio=1.05 solver.tridiag=pcr
}

sec3() {
    echo "== 3. betatron oscillation in an ion channel =="
    $QS betatron.in > /dev/null
    python3 -c "
import sys; sys.path.insert(0,'../tools')
from quarz_read import read_beamlog
import numpy as np
b=read_beamlog('out_betatron/beams.txt')['witness']; t=b['t']; rr=b['r_rms']; w=1/np.sqrt(2*1000)
print('max |r_rms - r0 |cos(w_b t)|| / r0 = %.2e' % (abs(rr-rr[0]*abs(np.cos(w*t))).max()/rr[0]))"
}

sec4() {
    echo "== 4. witness energy gain in a rigid-driver blowout =="
    $QS gain.in time.steps=$(q 20 8) driver.nparticles=$(q 500000 100000) > /dev/null
    python3 -c "
import sys; sys.path.insert(0,'../tools')
from quarz_read import read_beamlog
import numpy as np
b=read_beamlog('out_gain/beams.txt')['witness']
print('d<gamma>/dt = %.4f   (-Ez at xi=7 from the blowout run: 0.4471)' % np.polyfit(b['t'],b['gamma_mean'],1)[0])"
}

sec5() {
    echo "== 5. pinched witness + ion motion: grid comparison (reference takes ~1 min) =="
    im() { name=$1; shift; $QS ../examples/pwfa_ion_motion.in time.steps=0 output.dir=out_im_$name "$@" > /dev/null; }
    if [ "$QUICK" = 0 ]; then
        im stretched
        im u001 grid.type=uniform grid.dr=0.01
        im u0005 grid.type=uniform grid.dr=0.005
        im u0001 grid.type=uniform grid.dr=0.00025 xi.min=-7.3
        python3 im_compare.py
    else
        im stretched xi.min=-7.3
        im u001 grid.type=uniform grid.dr=0.01 xi.min=-7.3
        im qref xi.min=-7.3 "grid.regions=0.05:0.000125 2.5:0.0025 8.0:0.0125"
        python3 im_compare.py qref u001 stretched
    fi
}

sec6() {
    echo "== 6. azimuthal mode 1: displaced driver vs translated axisymmetric solution =="
    $QS linear.in xi.min=-12 driver.analytic=1 driver.n0=0.01 output.dir=out_m1_ref > /dev/null
    $QS linear.in xi.min=-12 driver.analytic=1 driver.n0=0.01 modes=1 driver.x0=0.01 output.dir=out_m1_shift > /dev/null
    echo " linear regime (d = 0.01):"
    python3 check_shift2.py out_m1_ref out_m1_shift 0.01 3 -1e9 1e9 0.15 2>/dev/null
    [ "$QUICK" = 1 ] && { rm -rf out_m1_ref out_m1_shift; return 0; }
    B="blowout.in xi.min=-9 xi.step=0.005 grid.type=regions grid.max_ratio=1.05 driver.analytic=1"
    $QS $B "grid.regions=0.5:0.0025 2.5:0.01 8:0.05" output.dir=out_m1_bref > /dev/null
    $QS $B "grid.regions=0.5:0.0025 2.5:0.01 8:0.05" modes=1 driver.x0=0.002 output.dir=out_m1_bshift > /dev/null
    echo " blowout, inside the first bucket (d = 0.002):"
    python3 check_shift2.py out_m1_bref out_m1_bshift 0.002 1.0 -8 0 0.15 2>/dev/null
    rm -rf out_m1_ref out_m1_shift out_m1_bref out_m1_bshift   # large files
}

sec7() {
    echo "== 7. azimuthal mode 1: centroid betatron oscillation of an offset beam =="
    $QS betatron.in modes=1 witness.x0=0.05 witness.nsym=4 output.every=0 output.dir=out_m1_cbt > /dev/null
    python3 -c "
import sys; sys.path.insert(0,'../tools')
from quarz_read import read_beamlog
import numpy as np
b=read_beamlog('out_m1_cbt/beams.txt')['witness']; t=b['t']; w=1/np.sqrt(2*1000); xc=b['x_mean']
print('max |x_c - x0 cos(w_b t)|/x0 = %.2e,  max |y_c|/x0 = %.1e' % (abs(xc-xc[0]*np.cos(w*t)).max()/xc[0], abs(b['y_mean']).max()/xc[0]))"
}

sec8() {
    echo "== 8. function parser: parsed profiles vs built-in ones (must agree to round-off) =="
    B="blowout.in xi.min=-9 driver.analytic=1"
    $QS $B output.dir=out_p_ref > /dev/null
    $QS $B "plasma.density(x,y,z)=1" output.dir=out_p_1 > /dev/null
    python3 cmp_fields.py out_p_ref out_p_1 'uniform: built-in vs parsed "1"' -8.5
    $QS $B plasma.radial=channel plasma.channel_depth=0.3 plasma.channel_radius=1.5 output.dir=out_p_c1 > /dev/null
    $QS $B my_constants.dn=0.3 my_constants.rc=1.5 "plasma.density(x,y,z)=1 + dn*(x^2+y^2)/rc^2" output.dir=out_p_c2 > /dev/null
    python3 cmp_fields.py out_p_c1 out_p_c2 "channel: built-in vs parsed" -8.5
    $QS $B driver.cut=99 driver.profile=parsed "driver.density(x,y,xi)=10*exp(-(x^2+y^2)/(2*0.3^2)-(xi+3)^2/2)" output.dir=out_p_b > /dev/null
    python3 cmp_fields.py out_p_ref out_p_b "analytic driver: built-in vs parsed" -8.5
    rm -rf out_p_*
}

sec9() {
    echo "== 9. MPI (decomposition along xi) vs serial with beams.xi_shape = ngp =="
    if command -v mpirun > /dev/null 2>&1; then
        MPIRUN="mpirun --oversubscribe -np"
        [ "$(id -u)" = "0" ] && MPIRUN="mpirun --allow-run-as-root --oversubscribe -np"
        export OMP_NUM_THREADS=1
        G="gain.in driver.nparticles=$(q 500000 100000) time.steps=$(q 20 4) output.every=$(q 10 2) output.beam_every=$(q 10 2) output.beam_slices=50"
        $QS $G beams.xi_shape=ngp output.dir=out_mpi_s > /dev/null
        $MPIRUN 2 $QS $G output.dir=out_mpi_p2 > /dev/null
        echo " witness gain, 2 ranks (expected: bit-identical, 0):"
        python3 cmp_runs.py out_mpi_s out_mpi_p2 0 || true
        $QS mpi_slip.in time.steps=$(q 24 8) beams.xi_shape=ngp output.dir=out_mpi_s2 > /dev/null
        $MPIRUN 3 $QS mpi_slip.in time.steps=$(q 24 8) output.dir=out_mpi_p3 > /dev/null
        echo " slipping beam + mobile ions + m = 1, 3 ranks (expected: round-off from particle order):"
        python3 cmp_runs.py out_mpi_s2 out_mpi_p3 1e-6 || true
        rm -rf out_mpi_*
    else
        echo " (mpirun not found - skipped)"
    fi
}

sec10() {
    echo "== 10. openPMD output (needs openPMD-api in the build and the openpmd-api Python module) =="
    rm -rf out_opmd_* out_opmd.log   # an aborted earlier run may have left other iterations behind
    if python3 -c "import openpmd_api" 2> /dev/null; then
    export OMP_NUM_THREADS=1   # deterministic deposits: bit-identical comparisons
    H="../examples/hosing.in time.steps=$(q 4 2) output.every=2 output.beam_every=2 driver.nparticles=$(q 40000 8000) xi.min=-$(q 6 4) beams.xi_shape=ngp output.format=both units.n0_cm3=1e17"
        if $QS $H output.openpmd_grid=native output.dir=out_opmd_nat > out_opmd.log 2>&1; then
            echo " native-node openPMD vs native files (expected 0):"; python3 check_openpmd.py out_opmd_nat native | tail -1
            # more radial nodes than an HDF5 attribute holds (8181): with coordinate data sets the nodes are a data set
            # and the files must equal the native ones; without them (released openPMD-api) the run must stop at the
            # start with a clear message. Either outcome prints the same line.
            if $QS betatron.in time.steps=0 output.every=1 grid.type=uniform grid.dr=0.0004 output.format=both output.openpmd_grid=native \
                    units.n0_cm3=1e17 witness.nparticles=2000 output.dir=out_opmd_big > out_opmd_big.log 2>&1; then
                d=$(python3 check_openpmd.py out_opmd_big native | tail -1)
                [ "$d" = "max relative difference openPMD vs native: 0.00e+00" ] && r=OK || r="FAIL ($d)"
            else
                grep -q "holds at most 8181" out_opmd_big.log && r=OK || r="FAIL ($(grep ERROR out_opmd_big.log | head -1))"
            fi
            echo " native-node openPMD with 10001 radial nodes: written and equal to the native files (coordinate data sets),"
            echo "  or refused at the start with a clear message (attribute form, limit 8181 nodes): $r"
            if python3 -c "import vtk" 2> /dev/null; then
                python3 ../tools/paraview/make_rectilinear_testfiles.py out_opmd_pv > /dev/null
                F=$(ls out_opmd_nat/openpmd/*.h5 | head -1)
                echo " ParaView openPMD reader with rectilinear meshes (tools/paraview, vtk module; expected PASS):"
                python3 ../tools/paraview/test_openpmd_reader.py ../tools/paraview/openPMDRectilinearReader.py \
                    "quarz:$F" cart:out_opmd_pv/cart3d_xyz.h5 cart:out_opmd_pv/cart3d_zyx.h5 cart:out_opmd_pv/cart2d_xz.h5 \
                    theta:out_opmd_pv/theta_dataset.h5 regular:out_opmd_pv/cart3d_regular.h5 2> /dev/null | grep -E "PASS|FAIL"
            fi
            $QS $H output.dir=out_opmd_uni > /dev/null 2>&1
            echo " uniform openPMD grid vs interpolated native data (expected round-off):"; python3 check_openpmd.py out_opmd_uni uniform | tail -1
            local X="xyz_ion.in xi.step=0.1 grid.ny=20 grid.type=regions w.n0=0.1 w.sigma_x=0.3 w.sigma_y=0.6 w.sigma_xi=0.3 w.xi0=-6 w.gamma=20 w.nparticles=2000 beams.xi_shape=ngp output.beam_every=1 output.format=both
                laser.k0=20 laser.a0=0.01 laser.w0=1 laser.wy=1 laser.L0=0.5 laser.xi0=-5"
            for g in native uniform; do $QS $X "beams=driver w" "grid.regions=1:0.05 4:0.2" output.openpmd_grid=$g output.dir=out_opmd_x$g > /dev/null 2>&1; done
            echo " geometry xyz, cartesian meshes (x, y, z) with a laser and an ionized gas vs native files, native x nodes and uniform x (expected round-off):"
            python3 check_openpmd.py out_opmd_xnative native | tail -1; python3 check_openpmd.py out_opmd_xuniform uniform | tail -1
            $QS ../paper/inputs/evo_s1.in time.steps=0 output.every=1 diag.names=pmd diag.pmd.every=1 diag.pmd.format=openpmd \
                 diag.pmd.openpmd_backend=json "diag.pmd.fields=ez psi" diag.pmd.beams=witness diag.pmd.particle_stride=5 \
                 diag.pmd.xi_stride=2 diag.pmd.rmax=0.5 output.dir=out_grpo > /dev/null 2>&1
            echo " openPMD group (E_z, psi, witness every 5th particle, every 2nd slice):"
            python3 group_openpmd_check.py out_grpo/pmd/openpmd/data_000000.json 0 E.z,psi witness 901 40000 || true
            rm -rf out_grpo
            if command -v mpirun > /dev/null 2>&1; then
                MPIRUN="mpirun --oversubscribe -np"; [ "$(id -u)" = "0" ] && MPIRUN="mpirun --allow-run-as-root --oversubscribe -np"
                OMP_NUM_THREADS=1 $MPIRUN 2 $QS $H output.format=openpmd output.dir=out_opmd_p2 > /dev/null 2>&1
                echo " 2 MPI ranks vs serial (expected 0):"; python3 cmp_openpmd.py out_opmd_uni out_opmd_p2
                OMP_NUM_THREADS=1 $MPIRUN 2 $QS $H output.format=openpmd output.openpmd_grid=native output.dir=out_opmd_p2n > /dev/null 2>&1
                echo " 2 MPI ranks vs serial, native nodes (expected 0):"; python3 cmp_openpmd.py out_opmd_nat out_opmd_p2n
                for g in native uniform; do OMP_NUM_THREADS=1 $MPIRUN 2 $QS $X time.dt=0.1 time.steps=1 "beams=driver w" "grid.regions=1:0.05 4:0.2" output.openpmd_grid=$g output.dir=out_opmd_y$g > /dev/null 2>&1; done
                echo " geometry xyz, 2 MPI ranks, 2 steps vs the native files (native x nodes, uniform x) and vs serial (expected round-off; 0):"
                python3 check_openpmd.py out_opmd_ynative native | tail -1; python3 check_openpmd.py out_opmd_yuniform uniform | tail -1
                $QS $X time.dt=0.1 time.steps=1 "beams=driver w" "grid.regions=1:0.05 4:0.2" output.openpmd_grid=native output.dir=out_opmd_yser > /dev/null 2>&1
                python3 cmp_openpmd.py out_opmd_yser out_opmd_ynative
            fi
        else
            echo " (this build has no openPMD support - skipped)"
        fi
        rm -rf out_opmd_* out_opmd.log
    else
        echo " (python module openpmd_api not found - skipped)"
    fi
}

sec11() {
    echo "== 11. laser envelope solver =="
    $QS laser_vacuum.in > /dev/null
    echo " diffraction in vacuum (k0 = 20, w0 = 2, through the focus; BDF2 in xi):"; python3 laser_check.py vacuum out_laser_vac 20 2 40 0.1
    $QS laser_linear.in > /dev/null
    echo " linear wake (a0 = 0.05) vs (d^2/dxi^2 + 1) psi = <a^2>/2 (difference = O(a0^2) nonlinearity):"; python3 laser_check.py linear out_laser_lin 0.05 3 1.4142135623730951 -4
    $QS laser_channel.in time.dt=$(q 2.5 5) time.steps=$(q 120 60) > /dev/null
    echo " matched parabolic channel (stretched grid):"; python3 laser_check.py channel out_laser_ch 10 3
    $QS laser_vacuum.in laser.l=1 output.every=40 output.fields=a output.dir=out_laser_lg > /dev/null
    echo " LG_01 vortex (laser.l = 1) through the focus vs the Laguerre-Gaussian beam:"; python3 laser_check.py vortex out_laser_lg 20 2 40 0.1 1
    if python3 ../tools/make_lasy_gaussian.py out_laser_vac.h5 20 2 1.5 0.1 2> /dev/null && $QS laser_vacuum_file.in > /dev/null 2>&1; then
        echo " the same pulse from a LASY file (laser.file, exact vacuum propagation to the box):"; python3 laser_check.py vacuum out_laser_file 20 2 40 0.1
    else echo " LASY file (laser.file): skipped (no h5py, or a build without HDF5)"; fi
    $QS laser_vacuum.in laser.xi_scheme=trapezoid output.dir=out_laser_trap > /dev/null
    echo " vacuum diffraction with the trapezoid in xi (laser.xi_scheme = trapezoid, neutral):"; python3 laser_check.py vacuum out_laser_trap 20 2 40 0.1
    $QS laser_comb.in > /dev/null
    echo " comb of lines (laser.comb_a; luminal ladder lo6, 5 lines in LG_0..LG_4) vs its definition and the line energies:"; python3 comb_check.py init out_laser_comb
    for s in trapezoid bdf2; do
        $QS laser_comb.in laser.xi_scheme=$s "laser.comb_a=1e-4 1e-4" "laser.comb_lambda_um=1.213347 0.89479" "laser.comb_p=0 4" \
            grid.regions=50:0.1 xi.min=-40 laser.xi0=-20 laser.fwhm=25 time.steps=$(q 40 20) output.every=$(q 4 2) output.dir=out_laser_comb_$s > out_laser_comb_$s.log
    done
    echo " two weak comb lines (q = -2 in LG_0, q = +2 in LG_4) in the channel: phase rates vs the discrete dispersion relation:"
    for s in trapezoid bdf2; do python3 comb_check.py drift out_laser_comb_$s 13.23415 9.2582 9.2 0.15707963267948966 $s -2 0 2 4; done
    rm -f out_laser_comb_*.log
    [ "$QUICK" = 1 ] && { rm -rf out_laser_*; return 0; }
    S="laser_selffocus.in grid.rmax=90 grid.regions=40:0.2 90:0.5 xi.step=0.1 time.dt=100 time.steps=40 laser.w0=20"
    $QS $S laser.a0=0.4 electrons.density=1e-9 output.dir=out_laser_sf0 > /dev/null
    $QS $S laser.a0=0.2 output.dir=out_laser_sf05 > /dev/null
    $QS $S laser.a0=0.4 output.dir=out_laser_sf2 > /dev/null
    echo " relativistic self-focusing, P/Pc = 0 (vacuum: 1 .97 .894 .8 .707), 0.5, 2:"
    python3 laser_check.py selffocus out_laser_sf0 0.4 out_laser_sf05 0.2 out_laser_sf2 0.4
    rm -rf out_laser_*
}

sec12() {
    echo "== 12. ionization =="
    $QS ion_adk.in > /dev/null
    echo " field (ADK) ionization of H and He by a beam field: code vs independent ADK (Markov chain of the per-slice probabilities):"
    python3 ion_check.py adk out_ion_adk 1e17 16 0.01 gas:He:1e-4 hyd:H:1e-4
    $QS ion_laser.in gas.ppc=$(q 96 16) > /dev/null
    echo " laser ionization of N (up to N5+), a0 = 0.1, 0.8 um at 1e17 cm^-3, wide spot: code vs cycle-resolved ADK and test particles:"
    python3 ion_check.py laser out_ion_laser 1e17 132 0.1 3 -10 N 1e-6 5 2>/dev/null
    S="time.steps=$(q 40 20) gas.ppc=$(q 8 4)"
    $QS ion_loss.in $S output.dir=out_ion_loss_on > /dev/null
    $QS ion_loss.in $S output.dir=out_ion_loss_off laser.ionization_losses=0 > /dev/null
    $QS ion_loss.in $S output.dir=out_ion_loss_pl plasma.species=electrons electrons.density=0.3 electrons.ppc=$(q 8 4) > /dev/null
    $QS ion_loss.in $S output.dir=out_ion_loss_noip laser.ionization_potential_loss=0 > /dev/null
    echo " ionization losses of the laser (H, a0 = 0.012): laser energy vs the sum over the born electrons:"
    python3 ion_loss_check.py out_ion_loss_on out_ion_loss_off out_ion_loss_pl 13.598 0.03 out_ion_loss_noip
    $QS ion_impact.in gas.ppc=$(q 32 8) gas.ionization.nsplit=$(q 2000 200) > /dev/null
    echo " impact ionization of Ar by a rigid 400 GeV proton beam (Bethe, M^2 = 4.22, C = 37.93; nsplit = 2000):"
    python3 ion_check.py impact out_ion_impact 1e15 4.22:37.93 10 1 15 -50 427 1
    $QS ion_impact.in gas.ppc=$(q 32 8) gas.ionization.nsplit=$(q 2000 200) gas.element=Rb output.dir=out_ion_impact_rb > /dev/null
    echo " built-in Bethe data for Rb vapour (M^2 = 5.89, C = 65.8: Kim et al. PRA 57, 246 (1998), high-energy limit;"
    echo " sigma = 2.46e-18 cm^2 at gamma = 427):"
    python3 ion_check.py impact out_ion_impact_rb 1e15 2.46e-18 10 1 15 -50 427 1
    $QS ion_impact.in gas.ppc=$(q 32 8) gas.ionization.nsplit=$(q 2000 200) gas.ionization.quiet=1 output.dir=out_ion_impact_q > /dev/null
    echo " the same with gas.ionization.quiet = 1 (quanta emitted by an accumulator, interleaved phases):"
    python3 ion_check.py impact out_ion_impact_q 1e15 4.22:37.93 10 1 15 -50 427 1
    $QS ion_adk.in gas.ionization.quiet=1 hyd.ionization.quiet=1 output.dir=out_ion_adk_q > /dev/null
    echo " ADK of H and He with ionization.quiet = 1 (whole particles: exponential thresholds of the optical depth):"
    python3 ion_check.py adk out_ion_adk_q 1e17 16 0.01 gas:He:1e-4 hyd:H:1e-4
    local G=""; for s in he ne ar kr xe; do G="$G $s.ppc=$(q 32 16) $s.ionization.nsplit=$(q 2000 1000)"; done
    $QS ion_impact_gases.in $G xi.step=$(q 0.1 0.25) > /dev/null
    echo " built-in Bethe data (Rieke & Prepejchal): impact ionization of dilute He, Ne, Ar, Kr, Xe by a rigid beam at"
    echo " gamma = 3.39 (minimum) vs the measured minimum cross-sections (Blum, Riegler & Rolandi, Table 1.2, +-4 %):"
    python3 ion_check.py impact_gases out_ion_gases 1e16 40 1 15 -50 3.39 he:1e-6:18.6:5.0 ne:1e-6:43.3:12.4 \
        ar:1e-6:90.3:25-28 kr:1e-6:-:- xe:1e-6:172:41-44
    rm -rf out_ion_*
}

sec13() {
    echo "== 13. adaptive sub-slicing of the plasma push (pusher.max_cells_per_step) =="
    # paper case (pinched witness, mobile ions, axis cell 5e-4), box to xi = 12, dxi = 0.01
    local P="../paper/inputs/conv_s1.in xi.min=-12 output.field_files=0"
    $QS $P xi.step=$(q 0.000625 0.0025) output.dir=out_ss_ref > out_ss_ref.log
    $QS $P xi.step=0.01 output.dir=out_ss_plain > out_ss_plain.log
    $QS $P xi.step=0.01 pusher.max_cells_per_step=1 output.dir=out_ss_sub > out_ss_sub.log
    echo " dxi = 0.01 without / with sub-slicing vs reference dxi = $(q 0.000625 0.0025) (relative r.m.s. errors on the axis):"
    python3 subslice_check.py out_ss_ref out_ss_plain out_ss_sub
    if [ -n "$MPIRUN" ]; then
        local S="$P xi.step=0.01 pusher.max_cells_per_step=1 beams.xi_shape=ngp xi.min=-$(q 12 10)"
        OMP_NUM_THREADS=1 $QS $S output.dir=out_ss_s > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 2 $QS $S output.dir=out_ss_p2 > /dev/null
        echo " with sub-slicing, 2 MPI ranks vs serial (expected: bit-identical, 0):"
        python3 cmp_runs.py out_ss_s out_ss_p2 0 || true
    fi
    rm -rf out_ss_*
}

sec14() {
    echo "== 14. regularization of the bubble back: radial smoothing of the plasma sources =="
    # paper case (pinched witness, mobile ions, axis cell 5e-4), box to xi = 12. Criterion: the fields
    # AFTER the closure spike converge in dxi and in the axis cell (the spike height need not).
    local P="../paper/inputs/conv_s1.in xi.min=-12 output.field_files=0" S="plasma.smooth_length=0.005"
    local XR=$(q 0.000625 0.00125) G="2.5:0.01 8.0:0.05" d
    $QS $P xi.step=$XR output.dir=out_sm_cold_ref > /dev/null
    $QS $P $S xi.step=$XR output.dir=out_sm_a5e-3_ref > /dev/null
    for d in 0.005 0.0025 $(q 0.00125 ""); do
        $QS $P xi.step=$d output.dir=out_sm_cold_dxi$d > /dev/null
        $QS $P $S xi.step=$d output.dir=out_sm_a5e-3_dxi$d > /dev/null
    done
    for h in 0.001 0.00025; do
        $QS $P $S xi.step=$(q 0.0025 0.005) "grid.regions=0.05:$h $G" output.dir=out_sm_a5e-3_h0=$h > /dev/null
    done
    echo " cold plasma, xi step vs reference dxi = $XR:"
    python3 smoothing_check.py out_sm_cold_ref out_sm_cold_dxi*
    echo " a = 0.005, xi step and axis cell h0 vs reference dxi = $XR, h0 = 5e-4:"
    python3 smoothing_check.py out_sm_a5e-3_ref out_sm_a5e-3_dxi* out_sm_a5e-3_h0=*
    echo " model difference a = 0.005 vs cold (both references; O(a)):"
    python3 smoothing_check.py out_sm_cold_ref out_sm_a5e-3_ref
    if [ -n "$MPIRUN" ]; then
        local M="$P $S xi.step=0.01 beams.xi_shape=ngp xi.min=-$(q 12 10)"
        OMP_NUM_THREADS=1 $QS $M output.dir=out_sm_s > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 2 $QS $M output.dir=out_sm_p2 > /dev/null
        echo " with smoothing, 2 MPI ranks vs serial (expected: bit-identical, 0):"
        python3 cmp_runs.py out_sm_s out_sm_p2 0 || true
    fi
    rm -rf out_sm_*
}

sec15() {
    echo "== 15. checkpoints / restart and diagnostic groups =="
    # restart: uninterrupted run A (checkpoint every 2 steps) vs run B restarted from step 2;
    # one OpenMP thread (with more, the atomic deposits are not bit-reproducible anyway)
    local E="../paper/inputs/evo_s1.in time.steps=$(q 6 4) output.every=1 output.beam_every=1 beams.xi_shape=ngp xi.step=$(q 0.005 0.01)"
    local C="checkpoint.every=2 checkpoint.keep=0" R="restart.from=out_rs_A/checkpoints/chk_000002"
    local L="../examples/lwfa_laser.in time.steps=$(q 4 2) output.every=1 output.beam_every=1 beams.xi_shape=ngp xe.ionization.born_dump=0"
    local O="../paper/inputs/evo_s1.in time.steps=2 output.every=2 output.beam_every=2 beams.xi_shape=ngp xi.step=$(q 0.005 0.01)"
    export OMP_NUM_THREADS=1
    $QS $E $C output.dir=out_rs_A > /dev/null
    $QS $E $R output.dir=out_rs_B > /dev/null
    echo " particle witness, mobile ions, serial restart (expected: bit-identical):"
    python3 restart_check.py out_rs_A out_rs_B 0 || true
    $QS $L checkpoint.every=1 checkpoint.keep=0 output.dir=out_rs_LA > /dev/null
    $QS $L restart.from=out_rs_LA/checkpoints/chk_000001 output.dir=out_rs_LB > /dev/null
    echo " laser envelope + witness, serial restart (expected: bit-identical):"
    python3 restart_check.py out_rs_LA out_rs_LB 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $E $C output.dir=out_rs_P2A > /dev/null
        $MPIRUN 2 $QS $E restart.from=out_rs_P2A/checkpoints/chk_000002 output.dir=out_rs_P2B > /dev/null
        echo " 2 ranks, restart with 2 ranks (expected: bit-identical):"
        python3 restart_check.py out_rs_P2A out_rs_P2B 0 || true
        $MPIRUN 3 $QS $E restart.from=out_rs_P2A/checkpoints/chk_000002 output.dir=out_rs_P3B > /dev/null
        echo " 2 ranks, restart with 3 ranks (particles redistributed; expected: <= round-off):"
        python3 restart_check.py out_rs_P2A out_rs_P3B 1e-10 || true
        $MPIRUN 2 $QS $L checkpoint.every=1 checkpoint.keep=0 output.dir=out_rs_L2A > /dev/null
        $MPIRUN 3 $QS $L restart.from=out_rs_L2A/checkpoints/chk_000001 output.dir=out_rs_L3B > /dev/null
        echo " laser, 2 ranks, restart with 3 ranks (envelope slices redistributed; expected: <= round-off):"
        python3 restart_check.py out_rs_L2A out_rs_L3B 1e-10 || true
    fi
    # restart into the same directory: the logs are truncated at the restart step and continued
    cp -r out_rs_A out_rs_C
    $QS $E restart.from=out_rs_C/checkpoints/chk_000002 output.dir=out_rs_C > /dev/null
    if diff -q out_rs_A/beams.txt out_rs_C/beams.txt > /dev/null; then
        echo " same-directory restart: beams.txt identical to the uninterrupted run  OK"
    else echo " same-directory restart: beams.txt differs  FAIL"; fi
    # pruning: keep = 2 leaves the two newest complete checkpoints
    $QS $E checkpoint.every=1 checkpoint.keep=2 output.every=0 output.beam_every=0 output.dir=out_rs_K > /dev/null
    echo " checkpoint.keep = 2, every step: kept $(ls out_rs_K/checkpoints | tr '\n' ' ')(expected: the two newest)"
    # diagnostic groups: exact subsets of the main output
    $QS $O diag.names=light diag.light.every=2 "diag.light.fields=ez psi ne" diag.light.rmax=1.0 diag.light.xi_stride=3 \
        diag.light.beams=witness diag.light.particle_stride=7 output.dir=out_grp > /dev/null
    echo " diagnostic group (ez psi ne, r <= 1, every 3rd slice, witness every 7th particle), serial:"
    python3 group_check.py out_grp out_grp/light ez,psi,ne 1.0 3 7 witness || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 3 $QS $O diag.names=light diag.light.every=2 "diag.light.fields=ez bth" diag.light.rmax=0.5 \
            diag.light.xi_stride=4 diag.light.beams=none output.dir=out_grp3 > /dev/null
        echo " diagnostic group (ez bth, r <= 0.5, every 4th slice), 3 ranks:"
        python3 group_check.py out_grp3 out_grp3/light ez,bth 0.5 4 1 none || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_rs_* out_grp*
}

sec16() {
    echo "== 16. adaptive time step =="
    local T=$(q 3000 1200)
    $QS adaptive_ramp.in time.t_end=$T > /dev/null
    echo " ion channel, density 1 -> 4, gamma 1000, 128 steps per betatron period:"
    python3 adaptive_check.py ramp out_adapt_ramp 128 1000 -1.5 -3 0 $T
    local D="adaptive_decel.in time.t_end=$(q 100 60)"
    $QS $D time.adaptive_lag=1 output.dir=out_ad_l1 > /dev/null
    $QS $D time.adaptive_lag=6 output.dir=out_ad_l6 > /dev/null
    echo " decelerating witness (gamma 50 -> 6), 32 steps per period, gamma known 1 and 6 steps late:"
    python3 adaptive_check.py safe out_ad_l1 32 1
    python3 adaptive_check.py safe out_ad_l6 32 6
    python3 adaptive_check.py compare out_ad_l6 out_ad_l1
    # MPI and restart: one OpenMP thread (bit-identity)
    export OMP_NUM_THREADS=1
    local M="adaptive_decel.in time.t_end=40 output.every=5 output.beam_every=5"
    $QS $M time.adaptive_lag=3 checkpoint.every=6 checkpoint.keep=0 checkpoint.dir=out_ad_chkA output.dir=out_ad_A > /dev/null
    $QS $M time.adaptive_lag=3 restart.from=out_ad_chkA/chk_000006 output.dir=out_ad_B > /dev/null
    echo " serial restart (expected: bit-identical):"
    python3 restart_check.py out_ad_A out_ad_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M checkpoint.every=6 checkpoint.keep=0 checkpoint.dir=out_ad_chkP output.dir=out_ad_PA > /dev/null
        echo " 2 ranks (lag 3) vs serial with lag 3 (expected: fields and particles bit-identical, beam log sums round-off; same time steps):"
        python3 cmp_runs.py out_ad_A out_ad_PA 1e-12 || true
        if diff <(grep -v "^#" out_ad_A/timestep.txt) <(grep -v "^#" out_ad_PA/timestep.txt) > /dev/null; then
            echo "  timestep.txt identical  OK"; else echo "  timestep.txt differs  FAIL"; fi
        $MPIRUN 2 $QS $M restart.from=out_ad_chkP/chk_000006 output.dir=out_ad_PB > /dev/null
        echo " 2 ranks, restart (expected: bit-identical):"
        python3 restart_check.py out_ad_PA out_ad_PB 0 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_adapt_ramp out_ad_*
}

sec17() {
    echo "== 17. GUI server (tools/quarz_gui.py, no browser) =="
    # QUARZ_TEST_REMOTE=1: also Slurm / ssh-to-localhost runs (not in the references)
    OMP_NUM_THREADS=1 python3 gui_check.py betatron.in $QS $(( 20000 + $$ % 20000 )) ${QUARZ_TEST_REMOTE:+--remote}
    rm -rf out_gui out_gui_* quarz_gui_*.out quarz_gui_job.sh quarz_gui_ssh.*
}

sec18() {
    echo "== 18. multiple Coulomb scattering of beam particles on the plasma =="
    # one thread: the random numbers hash the particle state, which round-off of threaded deposits changes
    export OMP_NUM_THREADS=1
    local NP=$(q 100000 40000)
    $QS scatter_free.in witness.nparticles=$NP > /dev/null
    python3 scatter_check.py free out_scat_free 20 100 10 10 1 1 1e6
    $QS scatter_free.in witness.nparticles=$NP scattering.Z=3 scattering.ion_charge=1 scattering.coulomb_log_electrons=7 \
        output.dir=out_scat_free3 > /dev/null
    python3 scatter_check.py free out_scat_free3 20 100 10 7 3 1 1e6
    $QS scatter_channel.in time.steps=$(q 200 80) output.beam_every=$(q 200 80) witness.nparticles=$NP > /dev/null
    python3 scatter_check.py channel out_scat_ch 1000 10 1e5
    local M="scatter_channel.in time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp witness.nparticles=20000"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_sc_chk output.dir=out_sc_A > /dev/null
    $QS $M restart.from=out_sc_chk/chk_000004 output.dir=out_sc_B > /dev/null
    echo " restart (expected: bit-identical, the random numbers depend on the particle state, not its index):"
    python3 restart_check.py out_sc_A out_sc_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_sc_P > /dev/null
        echo " 2 ranks vs serial (expected: particles bit-identical; fields at round-off, as without scattering):"
        python3 cmp_runs.py out_sc_A out_sc_P 1e-14 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_scat_* out_sc_*
}

sec19() {
    echo "== 19. two-stage runs: driver box -> rear boundary file -> witness box =="
    export OMP_NUM_THREADS=1
    local S1="xi.min=-5 beams=driver" S2="xi.max=-5.01 beams=witness"
    local N="driver.nparticles=$(q 200000 50000)"
    # (a) same time step: the stage-2 box reproduces the single run exactly
    $QS boundary.in $N output.dir=out_bnd_A > /dev/null
    $QS boundary.in $N $S1 boundary.write=out_bnd_a.bin output.dir=out_bnd_A1 > /dev/null
    $QS boundary.in $N $S2 boundary.read=out_bnd_a.bin output.dir=out_bnd_A2 > /dev/null
    echo " (a) rigid driver, same dt (expected: bit-identical):"
    python3 bnd_check.py fields out_bnd_A out_bnd_A2 6 6
    # (b) soft witness (gamma 30) with dt/4 in stage 2; rigid driver -> the boundary state is constant
    local W="witness.gamma=30 witness.emit_n=0.01 witness.sigma_r=0.1"
    $QS boundary.in $N $W time.dt=2.5 time.steps=24 output.every=24 output.beam_every=24 output.dir=out_bnd_B > /dev/null
    $QS boundary.in $N $W $S2 boundary.read=out_bnd_a.bin time.dt=2.5 time.steps=24 output.every=24 output.beam_every=24 \
        output.dir=out_bnd_B2 > /dev/null
    echo " (b) stage 2 with dt/4 between the stage-1 steps, rigid driver (expected: bit-identical):"
    python3 bnd_check.py fields out_bnd_B out_bnd_B2 24 24
    # (c) evolving driver (gamma 300): stage 1 with dt = 10, stage 2 with dt = 2.5, vs single runs
    local C="$W driver.rigid=0 driver.gamma=300 driver.emit_n=0.3"
    $QS boundary.in $N $C time.dt=2.5 time.steps=24 output.every=24 output.beam_every=24 output.dir=out_bnd_ref > /dev/null
    $QS boundary.in $N $C time.dt=10 time.steps=6 output.every=6 output.beam_every=6 output.dir=out_bnd_coarse > /dev/null
    $QS boundary.in $N $C $S1 boundary.write=out_bnd_c.bin output.dir=out_bnd_C1 > /dev/null
    $QS boundary.in $N $C $S2 boundary.read=out_bnd_c.bin time.dt=2.5 time.steps=24 output.every=24 output.beam_every=24 \
        output.dir=out_bnd_two > /dev/null
    echo " (c) evolving driver: single run dt = 2.5 (reference) vs two-stage (driver dt = 10, witness dt = 2.5) vs single dt = 10:"
    python3 bnd_check.py witness out_bnd_ref out_bnd_two out_bnd_coarse
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS boundary.in $N $S1 boundary.write=out_bnd_p.bin output.dir=out_bnd_P1 > /dev/null
        $MPIRUN 2 $QS boundary.in $N $S2 boundary.read=out_bnd_p.bin output.dir=out_bnd_P2 > /dev/null
        echo " (a) with 2 ranks in each stage (expected: bit-identical to the single serial run):"
        python3 bnd_check.py fields out_bnd_A out_bnd_P2 6 6
    fi
    unset OMP_NUM_THREADS
    rm -rf out_bnd_*
}

sec20() {
    echo "== 20. beam spin (Thomas-BMT) =="
    export OMP_NUM_THREADS=1
    # (a) pure ion channel: s_r = sin(kappa theta), electrons, muons, antiprotons
    $QS spin.in time.steps=$(q 200 100) output.beam_every=$(q 200 100) > /dev/null
    echo " (a) ion channel, analytic s_r = sin(kappa theta), kappa = gamma beta^2 (a + 1/(gamma+1)):"
    python3 spin_check.py channel out_spin $(q 200 100)
    # (b) gamma 3 witness in a wake (E_r, E_z, B_theta), a = 2 to make the B term count; reference RK4
    local NS=$(q 80 40) DT=$(q 0.5 1)
    $QS spin_wake.in witness.anomalous_moment=2 time.dt=$DT time.steps=$NS output.every=$NS output.beam_every=$NS > /dev/null
    echo " (b) wake, vs an RK4 integration of Lorentz + T-BMT in the stored fields (error ~ dt^2):"
    python3 spin_check.py wake out_spin_wake 0 $NS $DT 2
    # (c) multiple Coulomb scattering: s_perp = kappa theta_perp to first order
    $QS scatter_free.in "witness.spin=0 0 1" witness.nparticles=$(q 40000 10000) output.dir=out_spin_sc > /dev/null
    echo " (c) scattering only (expected slopes 1 - O((kappa theta)^2)):"
    python3 spin_check.py free out_spin_sc 20 0.00115965218128
    # (d) restart and 2 ranks bit-identical
    local M="spin.in time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp xe.ionization.born_dump=0"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_spin_chk output.dir=out_spin_A > /dev/null
    $QS $M restart.from=out_spin_chk/chk_000004 output.dir=out_spin_B > /dev/null
    echo " (d) restart (expected: bit-identical):"
    python3 restart_check.py out_spin_A out_spin_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_spin_P > /dev/null
        echo " 2 ranks vs serial (expected: particles and spins bit-identical; fields, beams.txt moments at round-off):"
        python3 cmp_runs.py out_spin_A out_spin_P 1e-8 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_spin*
}

sec21() {
    echo "== 21. trapped plasma electrons -> beam particles (Trojan-horse ionization injection) =="
    local N=$(q 30 10) N2=$(q 60 20)
    $QS trap.in time.steps=$N output.every=$N output.beam_every=$N > /dev/null
    echo " (a) H = gamma - p_z - psi = 1 - psi(birth), conserved through the conversion and the beam push:"
    python3 trap_check.py h out_trap $N
    $QS trap.in time.dt=0.1 time.steps=$N2 output.every=$N2 output.beam_every=$N2 output.dir=out_trap_dt > /dev/null
    echo " (b) trapped charge per unit time, dt = 0.2 vs 0.1 (expected: equal within the injection noise):"
    python3 trap_check.py rate out_trap $N 0.2 out_trap_dt $N2 0.1
    $QS trap.in time.steps=$N output.every=$N output.beam_every=$N pusher.max_qsa_factor=20 output.dir=out_trap_20 > /dev/null
    $QS trap.in time.steps=$N output.every=$N output.beam_every=$N pusher.max_qsa_factor=70 output.dir=out_trap_70 > /dev/null
    echo " (c) conversion threshold gamma/Delta = 35, 20, 70 (expected: the same trapped charge):"
    python3 trap_check.py thr out_trap out_trap_20 out_trap_70 $N
    # (d) with beam loading (not passive, 1 % helium): restart and 2 ranks bit-identical
    export OMP_NUM_THREADS=1
    local M="trap.in time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp hel_trapped.passive=0 he.density=0.01"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_trap_chk output.dir=out_trap_A > /dev/null
    $QS $M restart.from=out_trap_chk/chk_000004 output.dir=out_trap_B > /dev/null
    echo " (d) with beam loading: restart (expected: bit-identical):"
    python3 restart_check.py out_trap_A out_trap_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_trap_P > /dev/null
        echo " 2 ranks vs serial (expected: bit-identical):"
        python3 cmp_runs.py out_trap_A out_trap_P 1e-14 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_trap*
}

sec22() {
    echo "== 22. delta electrons of beam impact ionization (<species>.impact.secondary_energy) =="
    local D="ion_delta.in xe.ionization.nsplit=$(q 100000 20000) xi.step=$(q 0.1 0.25)"
    $QS $D > /dev/null
    local XE="8.04 72.35 34561:2,5453:2,5107:2,4786:4,1148.7:2,1002.1:2,940.6:4,689.0:4,676.4:6"
    echo " (a) dilute Xe, protons at gamma = 3.39: energy spectrum (J = 8.7 eV + free-electron tail of the n = 1-3 subshells)"
    echo "     and binary-collision angle vs the model:"
    python3 delta_check.py spectrum out_delta xe 8.7 1836.15 1 3.39 kinematic $XE
    $QS $D xe.impact.inner_shells_eV="100 1000" xe.impact.inner_shells_n="50 50" output.dir=out_delta_sh > /dev/null
    echo " (a2) artificial subshells (100 eV, 1 keV; 50 electrons each) to resolve the mixture:"
    python3 delta_check.py spectrum out_delta_sh xe 8.7 1836.15 1 3.39 kinematic 8.04 72.35 100:50,1000:50
    $QS $D b.mass=1 b.charge=-1 b.gamma=20 xe.impact.J_eV=2e6 output.dir=out_delta_e > /dev/null
    echo " (b) electrons at gamma = 20 (W_max = (gamma - 1)/2, Moller kinematics), J = 2 MeV to resolve the cut-off:"
    python3 delta_check.py spectrum out_delta_e xe 2e6 1 -1 20 kinematic $XE
    $QS $D xe.impact.secondary_angle=isotropic output.dir=out_delta_iso > /dev/null
    echo " (c) isotropic emission:"
    python3 delta_check.py spectrum out_delta_iso xe 8.7 1836.15 1 3.39 isotropic $XE
    $QS $D b.gamma=427 xe.impact.J_eV=5.11e6 output.dir=out_delta_fast > /dev/null
    echo " (d) 400 GeV protons, J = 5.11 MeV: fast delta electrons (gamma/Delta > 35) -> beam particles of electrons_trapped:"
    python3 delta_check.py trapped out_delta_fast xe 35
    export OMP_NUM_THREADS=1
    $QS $D xi.step=0.25 output.dir=out_delta_on > /dev/null
    $QS $D xi.step=0.25 xe.impact.secondary_energy=0 output.dir=out_delta_off > /dev/null
    echo " (e) the ionization itself does not change:"
    python3 delta_check.py same out_delta_on out_delta_off xe
    # (f) fast deltas as non-passive beam electrons that ionize the gas themselves: restart and MPI bit-identical
    local M="$D b.gamma=427 xe.impact.J_eV=5.11e6 xi.step=0.25 time.steps=$(q 6 4) output.every=2 output.beam_every=2 beams.xi_shape=ngp xe.ionization.born_dump=0"
    $QS $M checkpoint.every=2 checkpoint.keep=0 checkpoint.dir=out_delta_chk output.dir=out_delta_A > /dev/null
    $QS $M restart.from=out_delta_chk/chk_000002 output.dir=out_delta_B > /dev/null
    echo " (f) with fast deltas ionizing as beam electrons: restart (expected: bit-identical):"
    python3 restart_check.py out_delta_A out_delta_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_delta_P > /dev/null
        echo " 2 ranks vs serial (expected: bit-identical):"
        python3 cmp_runs.py out_delta_A out_delta_P 1e-14 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_delta*
}

sec23() {
    echo "== 23. electron-impact ionization by plasma electrons (<species>.ionization.electron_impact) =="
    local E="eimpact.in xe.ppc=$(q 64 16) xe.ionization.born_dump=0"
    echo " (a) dilute gas in mono-energetic electrons (u_z = +-u): ionized fraction vs 1 - exp(-n sigma v xi), Lotz formula"
    echo "     implemented independently in Python:"
    local u
    for u in 0.010836 0.0198 0.06259; do
        $QS $E ea.u_drift="0 0 $u" eb.u_drift="0 0 -$u" output.dir=out_eimp_$u > /dev/null
        python3 eimpact_check.py rate out_eimp_$u 1e16 $u 0.0005 0.0005 Xe:1e-4:0
    done
    $QS $E xe.z0=1 output.dir=out_eimp_z1 > /dev/null
    echo " (b) Xe+ -> Xe2+ (high-charge Lotz form, 5p^5):"
    python3 eimpact_check.py rate out_eimp_z1 1e16 0.0198 0.0005 0.0005 Xe:1e-4:1
    $QS $E xe.eimpact.table_0=eimpact_table.txt output.dir=out_eimp_tab > /dev/null
    echo " (c) cross-section table (eimpact_table.txt):"
    python3 eimpact_check.py rate out_eimp_tab 1e16 0.0198 0.0005 0.0005 Xe:1e-4:0:eimpact_table.txt
    local L="eimpact.in xe.density=1 ea.density=1e-5 eb.density=1e-5 sec.tail_dump=1"
    $QS $L xe.ionization.nsplit=$(q 10000000 2000000) ionization.electron_loss=continuous output.dir=out_eimp_loss > /dev/null
    echo " (d) dense Xe (1e16 cm^-3), dilute 100 eV electrons, continuous loss with excitation: energy vs RK4 of"
    echo "     dE/dxi = -n [sigma (Ip + <W>) + sum_j sigma_j W_j] |u|/Delta:"
    python3 eimpact_check.py loss out_eimp_loss 1e16 0.0198 Xe:1:0:exc ea eb 2> /dev/null
    $QS $L xe.ionization.nsplit=10000000 xe.excitation=0 ea.ppc=$(q 256 64) eb.ppc=$(q 256 64) output.dir=out_eimp_disc > /dev/null
    echo " (d2) discrete collisions (default), no excitation: mean energy vs RK4 (straggling: second order), energy lost by"
    echo "     all electrons vs sum of (Ip + W) over the electron-impact births:"
    python3 eimpact_check.py loss out_eimp_disc 1e16 0.0198 Xe:1:0 ea eb 2> /dev/null
    export OMP_NUM_THREADS=1
    local M="eimpact.in xe.density=1 ea.density=1e-5 eb.density=1e-5 xe.ionization.nsplit=1000000 xe.ionization.born_dump=0"
    M="$M ea.tail_dump=0 eb.tail_dump=0 xi.min=-200 time.steps=4 output.every=2"
    $QS $M checkpoint.every=2 checkpoint.keep=0 checkpoint.dir=out_eimp_chk output.dir=out_eimp_A > /dev/null
    $QS $M restart.from=out_eimp_chk/chk_000002 output.dir=out_eimp_B > /dev/null
    echo " (e) restart (expected: bit-identical):"
    python3 restart_check.py out_eimp_A out_eimp_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_eimp_P > /dev/null
        echo " 2 ranks vs serial (expected: bit-identical):"
        python3 cmp_runs.py out_eimp_A out_eimp_P 1e-14 || true
    fi
    M="$M xe.ionization.quiet=1"
    $QS $M checkpoint.every=2 checkpoint.keep=0 checkpoint.dir=out_eimp_chkq output.dir=out_eimp_qA > /dev/null
    $QS $M restart.from=out_eimp_chkq/chk_000002 output.dir=out_eimp_qB > /dev/null
    echo " (f) with xe.ionization.quiet = 1: restart (expected: bit-identical):"
    python3 restart_check.py out_eimp_qA out_eimp_qB 0 || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_eimp_qP > /dev/null
        echo " 2 ranks vs serial (expected: bit-identical):"
        python3 cmp_runs.py out_eimp_qA out_eimp_qP 1e-14 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_eimp*
}

sec24() {
    echo "== 24. 0D electron cascade in Xe: ionization + excitation (W-value) vs an independent event-by-event Monte Carlo =="
    local C="eimpact.in xe.density=1000 ea.density=1e-6 eb.density=1e-6 ea.ppc=64 eb.ppc=64 xe.ppc=16 xi.step=0.1 sec.tail_dump=1"
    C="$C xe.ionization.nsplit=2000000000"
    $QS $C xi.min=-300 output.dir=out_casc_100 > /dev/null
    $QS $C xi.min=-300 xe.excitation=0 output.dir=out_casc_100n > /dev/null
    echo " (a) 100 eV primaries (cascade_mc.py: same cross-sections, discrete collisions; measured W of Xe: 22.0 eV at high energy):"
    python3 eimpact_check.py cascade out_casc_100 100.16
    python3 eimpact_check.py cascade out_casc_100n 100.16 noexc
    if [ "$QUICK" = 0 ]; then
        $QS $C xi.min=-1000 ea.ppc=4 eb.ppc=4 xe.ppc=16 ea.u_drift="0 0 0.06259" eb.u_drift="0 0 -0.06259" output.dir=out_casc_1k > /dev/null
        echo " (b) 1 keV primaries:"
        python3 eimpact_check.py cascade out_casc_1k 999.94
    fi
    rm -rf out_casc*
}

sec25() {
    echo "== 25. beam shot noise: noise power of the macro-particle beam vs the real protons (Poisson), before and after 1 m of drift =="
    $QS shot_noise.in output.dir=out_shot_lat > /dev/null
    python3 shot_check.py out_shot_lat "quiet lattice (default loader)"
    $QS shot_noise.in p.rods=8 p.dr=0.5 p.shot_noise=1 output.dir=out_shot_rods > /dev/null
    python3 shot_check.py out_shot_rods "rods + shot noise (rods 8, dr 0.5, shot_noise 1)"
    if [ -n "$MPIRUN" ]; then
        export OMP_NUM_THREADS=1
        local M="shot_noise.in p.rods=8 p.dr=0.5 p.shot_noise=1 time.steps=2 output.every=1 output.beam_every=0 beams.xi_shape=ngp"
        $QS $M output.dir=out_shot_s > /dev/null
        $MPIRUN 2 $QS $M output.dir=out_shot_p > /dev/null
        echo " 2 ranks vs serial (expected: bit-identical):"
        python3 cmp_runs.py out_shot_s out_shot_p 1e-14 || true
    fi
    rm -rf out_shot*
}

sec26() {
    echo "== 26. stochastic radiation reaction (pusher.rr_model): 100 GeV electrons in an ion channel at 1e19 cm^-3 =="
    # chi ~ 2e-3, ~5 photons per particle: strongly non-Gaussian recoil. One thread (random numbers hash the state).
    export OMP_NUM_THREADS=1
    local R="radiation.in witness.nparticles=$(q 100000 20000)"
    $QS $R output.dir=out_rad_c > /dev/null
    $QS $R pusher.rr_model=stochastic output.dir=out_rad_s > /dev/null
    $QS $R pusher.rr_model=gaussian output.dir=out_rad_g > /dev/null
    echo " classical (imp_rr), stochastic (zero-inflated Gamma) and Gaussian (Fokker-Planck) recoil vs RK4 of the"
    echo " Landau-Lifshitz orbits; quantum variance = Sokolov-Ternov integrated along them, damped (linearized motion):"
    python3 radiation_check.py 1e19 100 out_rad_c out_rad_s out_rad_g
    local M="radiation.in pusher.rr_model=stochastic time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp"
    M="$M witness.nparticles=20000"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_rad_chk output.dir=out_rad_A > out_rad_A.log 2>&1
    $QS $M restart.from=out_rad_chk/chk_000004 output.dir=out_rad_B > /dev/null
    # bit-identical on CPU backends; a GPU build deposits with atomics in a run-dependent order: round-off
    local RTOL=0; grep -q -E "execution space: (OpenMP|Serial|Threads)" out_rad_A.log || RTOL=1e-12
    echo " restart (expected: bit-identical; on a GPU round-off, tolerance 1e-12):"
    python3 restart_check.py out_rad_A out_rad_B $RTOL verdict || true
    if [ -n "$MPIRUN" ]; then
        $MPIRUN 2 $QS $M output.dir=out_rad_P > /dev/null
        echo " 2 ranks vs serial (expected: particles bit-identical; fields at round-off):"
        python3 cmp_runs.py out_rad_A out_rad_P 1e-14 || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_rad*
}

sec27() {
    echo "== 27. longitudinal convention xi = z - t (beams move towards +xi): v1.0 decks, positions in the output =="
    export OMP_NUM_THREADS=1   # deterministic deposits: bit-identical comparison
    python3 ../tools/convert_deck.py v1_parsed_profiles.in -o out_conv_deck.in
    local O="time.steps=1 output.every=1 output.beam_every=1 output.dir"
    $QS out_conv_deck.in $O=out_conv_a > /dev/null
    $QS ../examples/parsed_profiles.in $O=out_conv_b > /dev/null
    echo " v1.0 deck converted by tools/convert_deck.py vs examples/parsed_profiles.in (expected bit-identical, 0):"
    python3 cmp_runs.py out_conv_a out_conv_b 0 || true
    refused() {   # <exit code> <message> <log>: the run must fail with this message
        if [ "$1" = 0 ]; then echo "ran (WRONG)"; else grep -q "$2" "$3" && echo "refused: $2" || echo "failed without the message (WRONG)"; fi
    }
    local r1=0 r2=0
    $QS v1_parsed_profiles.in $O=out_conv_v1 > out_conv_v1.log 2>&1 || r1=$?
    $QS ../examples/parsed_profiles.in xi.convention=t-z $O=out_conv_tz > out_conv_tz.log 2>&1 || r2=$?
    echo " the v1.0 deck unconverted, and xi.convention = t-z (expected: refused at startup):"
    echo "  $(refused $r1 'xi.convention is missing' out_conv_v1.log);  $(refused $r2 'only z-t is supported' out_conv_tz.log)"
    echo " output files of QUARZ v1.0.0 (written here in the v1 formats from this run's files; v1_files_check.py):"
    python3 v1_files_check.py fields out_conv_a/fields_000001.bin out_conv_v2fields.bin
    python3 v1_files_check.py cmpfields out_conv_a/fields_000001.bin out_conv_v2fields.bin
    python3 v1_files_check.py dump out_conv_a/beam_driver_000001.bin out_conv_v1dump.bin
    local r3=0
    $QS ../examples/parsed_profiles.in $O=out_conv_d1 driver.profile=file driver.file=out_conv_v1dump.bin > out_conv_d1.log 2>&1 || r3=$?
    python3 ../tools/convert_deck.py --beam-file out_conv_v1dump.bin out_conv_v2dump.bin
    cmp -s out_conv_v2dump.bin out_conv_a/beam_driver_000001.bin && r=identical || r=DIFFERENT
    echo "  beam dump without header: $(refused $r3 'no QUARZDMP header' out_conv_d1.log);  convert_deck.py --beam-file: $r"
    echo "   to the v2 dump;  quarz_read: $(python3 v1_files_check.py cmpdump out_conv_a/beam_driver_000001.bin out_conv_v1dump.bin)"
    echo " gamma = 3 beam drifting in vacuum (betatron.in without plasma, xi0 = -2):"
    $QS betatron.in time.steps=2 output.every=2 output.beam_every=2 witness.gamma=3 "plasma.density(x,y,z)=0" output.dir=out_conv_c > /dev/null
    python3 convention_check.py out_conv_c -4 0 -2 2
    rm -rf out_conv_*
}

sec28() {
    echo "== 28. beam import from native particle dumps (<beam>.profile = file, <beam>.file = beam_<name>_NNNNNN.bin) =="
    export OMP_NUM_THREADS=1   # deterministic deposits: bit-identical comparisons
    local B="betatron.in output.every=0 witness.nparticles=$(q 20000 4000)" F="witness.profile=file witness.file"
    $QS $B time.steps=2 output.beam_every=2 output.dir=out_imp_src > /dev/null
    $QS $B time.steps=0 output.beam_every=1 $F=out_imp_src/beam_witness_000002.bin output.dir=out_imp_re > /dev/null
    cmp -s out_imp_src/beam_witness_000002.bin out_imp_re/beam_witness_000000.bin && r=identical || r=DIFFERENT
    echo " imported dump written again at step 0 vs the file (expected identical): $r"
    $QS $B time.steps=0 output.beam_every=1 $F=out_imp_src/beam_witness_000002.bin witness.read_block=777 output.dir=out_imp_blk > /dev/null
    cmp -s out_imp_re/beam_witness_000000.bin out_imp_blk/beam_witness_000000.bin && r=identical || r=DIFFERENT
    echo " read in blocks of 777 particles vs the default block (expected identical): $r"
    python3 -c "
import sys; sys.path.insert(0, '../tools')
import numpy as np
from quarz_read import read_dump
a = read_dump('out_imp_src/beam_witness_000002.bin')[0]
np.savetxt('out_imp_src/witness.txt', a, fmt='%.17g')"
    $QS $B time.steps=2 output.every=1 output.beam_every=1 $F=out_imp_src/beam_witness_000002.bin output.dir=out_imp_bin > /dev/null
    $QS $B time.steps=2 output.every=1 output.beam_every=1 $F=out_imp_src/witness.txt output.dir=out_imp_txt > /dev/null
    echo " 2 steps from the dump vs from the same particles as a text file (expected bit-identical, 0):"
    python3 cmp_runs.py out_imp_bin out_imp_txt 0 || true
    # spins: kept with <beam>.spin, dropped without it
    local S="spin.in time.steps=2 output.beam_every=2 beams=muons"
    $QS $S output.dir=out_imp_ssrc > /dev/null
    $QS $S time.steps=0 output.beam_every=1 muons.profile=file muons.file=out_imp_ssrc/beam_muons_000002.bin output.dir=out_imp_sre > /dev/null
    cmp -s out_imp_ssrc/beam_muons_000002.bin out_imp_sre/beam_muons_000000.bin && r=identical || r=DIFFERENT
    echo " beam with spin (10 doubles per particle), written again (expected identical): $r"
    $QS $S time.steps=0 output.beam_every=1 muons.spin= muons.profile=file muons.file=out_imp_ssrc/beam_muons_000002.bin \
        output.dir=out_imp_sno > /dev/null 2>&1
    python3 -c "
import sys; sys.path.insert(0, '../tools')
import numpy as np
from quarz_read import read_dump
a = read_dump('out_imp_ssrc/beam_muons_000002.bin')[0][:, :7]
b = read_dump('out_imp_sno/beam_muons_000000.bin')[0]
print(' the same dump into a beam without spin: %d particles, x y p xi w %s' % (len(b), 'identical' if np.array_equal(a, b) else 'DIFFERENT'))"
    head -c 1000 out_imp_src/beam_witness_000002.bin > out_imp_cut.bin
    $QS $B time.steps=0 $F=out_imp_cut.bin output.dir=out_imp_cut > out_imp_cut.log 2>&1 && r="no error (WRONG)" || r="$(grep -o 'is not a native beam dump' out_imp_cut.log | head -1)"
    echo " truncated file: $r"
    if [ -n "$MPIRUN" ]; then
        local M="$B time.steps=2 output.every=1 output.beam_every=1 beams.xi_shape=ngp $F=out_imp_src/beam_witness_000002.bin"
        OMP_NUM_THREADS=1 $QS $M output.dir=out_imp_s > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 2 $QS $M output.dir=out_imp_p > /dev/null
        echo " 2 ranks vs serial, both from the dump (expected: particles bit-identical; fields round-off at the rank boundary; beam log"
        echo " round-off of the sums over the ranks, relative to the near-zero centroid <x> ~ 2e-6):"
        python3 cmp_runs.py out_imp_s out_imp_p 1e-5 --exact axis,dumps --roundoff fields || true
    fi
    rm -rf out_imp_*
}

sec29() {
    echo "== 29. beam import from openPMD (<beam>.profile = openpmd): QUARZ files and other codes' conventions =="
    export OMP_NUM_THREADS=1   # deterministic deposits: bit-identical comparisons
    if ! python3 -c "import openpmd_api" 2> /dev/null || ! $QS betatron.in time.steps=0 output.every=1 output.format=openpmd \
            witness.nparticles=200 output.dir=out_op_probe > /dev/null 2>&1; then
        echo " (no openPMD support in this build or no openpmd-api Python module - skipped)"; rm -rf out_op_*; return 0
    fi
    local B="betatron.in output.every=0 witness.nparticles=$(q 20000 4000)" R="time.steps=0 output.beam_every=1 witness.profile=openpmd"
    for U in si normalised; do
        local X=""; [ $U = si ] && X="units.n0_cm3=1e17"
        $QS $B $X time.steps=2 output.beam_every=2 output.format=both output.dir=out_op_$U > /dev/null
        $QS $B $X $R witness.file=out_op_$U/openpmd/data_000002.h5 output.dir=out_op_${U}_re > /dev/null
    done
    echo " QUARZ openPMD output of step 2 imported and written again at step 0 vs the native dump of step 2:"
    python3 -c "
import sys; sys.path.insert(0, '../tools')
import numpy as np
from quarz_read import read_dump
for U in ('si', 'normalised'):
    a = read_dump(f'out_op_{U}/beam_witness_000002.bin')[0]
    b = read_dump(f'out_op_{U}_re/beam_witness_000000.bin')[0]
    d = max(np.abs(a[:, c] - b[:, c]).max() / np.abs(a[:, c]).max() for c in range(7)) if a.shape == b.shape else 1.0
    print('  %-10s %d particles, max rel. difference %.1e  (expected: SI round-off, normalised 0)' % (U, len(b), d))"
    python3 openpmd_import_check.py write out_op_syn
    local G="betatron.in output.every=0 time.steps=0 output.beam_every=1 xi.min=-8 grid.rmax=4 units.n0_cm3=1e17"
    $QS $G witness.profile=openpmd witness.file=out_op_syn/foreign_si_000007.h5 witness.openpmd_species=beam \
        witness.openpmd_xi_shift=-0.5 output.dir=out_op_fsi > /dev/null
    local N="beams=pbar pbar.profile=openpmd pbar.file=out_op_syn/foreign_norm_000003.h5 pbar.openpmd_units=normalised pbar.openpmd_n0_cm3=4e17"
    $QS $G $N output.dir=out_op_fn > out_op_fn.log   # charge and mass from the file (not in the deck)
    echo " synthetic files of other codes vs the expected beam (computed independently in Python; expected round-off):"
    python3 openpmd_import_check.py compare out_op_fsi/beam_witness_000000.bin out_op_syn/expected_si.npy
    $QS $G witness.profile=openpmd witness.file=out_op_syn/foreign_si_000007.h5 witness.openpmd_species=beam \
        witness.openpmd_xi_shift=-0.5 witness.read_block=777 output.dir=out_op_fsb > /dev/null
    cmp -s out_op_fsi/beam_witness_000000.bin out_op_fsb/beam_witness_000000.bin && r=identical || r=DIFFERENT
    echo "  si, read in blocks of 777 particles vs the default block (expected identical): $r"
    python3 openpmd_import_check.py compare out_op_fn/beam_pbar_000000.bin out_op_syn/expected_norm.npy
    echo " charge and mass taken from the file when the deck has none: $(grep -o 'from the openPMD species:.*' out_op_fn.log)"
    $QS $G $N pbar.mass=1 output.dir=out_op_m1 > out_op_m1.log
    python3 -c "
import sys; sys.path.insert(0, '../tools')
import numpy as np
from quarz_read import read_dump
a = read_dump('out_op_m1/beam_pbar_000000.bin')[0]
e = np.load('out_op_syn/expected_norm.npy'); q = a[:, 2:5] / e[:, 2:5]
print(' deck mass 1 instead of the file\'s: warning given: %d; gamma beta / the file\'s = %.10f ... %.10f (expected 1: velocity kept)'
      % (open('out_op_m1.log').read().count('differs from pbar.mass'), q.min(), q.max()))"
    # particle_stride: recorded in the file; weights unchanged unless <beam>.openpmd_scale_stride = 1
    $QS $B units.n0_cm3=1e17 time.steps=0 output.every=0 output.beam_every=1 output.format=openpmd output.particle_stride=4 output.dir=out_op_st > /dev/null
    $QS $B units.n0_cm3=1e17 $R witness.file=out_op_st/openpmd/data_000000.h5 output.dir=out_op_st0 > out_op_st0.log
    $QS $B units.n0_cm3=1e17 $R witness.file=out_op_st/openpmd/data_000000.h5 witness.openpmd_scale_stride=1 output.dir=out_op_st1 > /dev/null
    echo " particle_stride = 4: charge of the import / of the original beam: $(python3 openpmd_import_check.py charge \
out_op_st0/beam_witness_000000.bin out_op_si/beam_witness_000000.bin), with openpmd_scale_stride = 1: $(python3 openpmd_import_check.py \
charge out_op_st1/beam_witness_000000.bin out_op_si/beam_witness_000000.bin); warning given: $(grep -c 'every 4-th particle' out_op_st0.log)"
    # spins
    local S="spin.in time.steps=2 output.beam_every=2 beams=muons"
    $QS $S output.format=both output.dir=out_op_sp > /dev/null
    $QS $S time.steps=0 output.beam_every=1 muons.profile=openpmd muons.file=out_op_sp/openpmd/data_000002.h5 output.dir=out_op_spre > /dev/null
    python3 -c "
import sys; sys.path.insert(0, '../tools')
import numpy as np
from quarz_read import read_dump
a = read_dump('out_op_sp/beam_muons_000002.bin')[0]
b = read_dump('out_op_spre/beam_muons_000000.bin')[0]
r = lambda c: max(np.abs(a[:, c] - b[:, c]).max() / np.abs(a[:, c]).max() for c in c)
print(' muons with spin (normalised units) imported and written again vs the native dump: %d particles; spins %.1e,'
      ' x y xi w %.1e, momenta %.1e (expected: 0, 0, round-off of the mass factor 206.77)' % (len(b), r([7, 8, 9]), r([0, 1, 5, 6]), r([2, 3, 4])))"
    # QUARZ v1.0.0 file (lab frame z = t - xi_v1), written by v1_files_check.py from the dump of step 2, t = 12.5
    mkdir -p out_op_v1
    python3 v1_files_check.py opmd out_op_si/beam_witness_000002.bin 12.5 1e17 out_op_v1/data_%06T.h5
    $QS $B units.n0_cm3=1e17 $R witness.file=out_op_v1/data_000005.h5 output.dir=out_op_v1re > out_op_v1re.log
    echo " QUARZ v1.0.0 openPMD file (lab frame, SI, t = 12.5) imported vs the dump it was written from (expected round-off):"
    echo "  $(python3 v1_files_check.py cmpbeam out_op_si/beam_witness_000002.bin out_op_v1re/beam_witness_000000.bin);  note in the log: $(grep -c 'a QUARZ v1 file (lab frame' out_op_v1re.log)"
    if [ -n "$MPIRUN" ]; then
        local M="$B units.n0_cm3=1e17 time.steps=2 output.every=1 output.beam_every=1 beams.xi_shape=ngp witness.profile=openpmd witness.file=out_op_si/openpmd/data_000002.h5"
        OMP_NUM_THREADS=1 $QS $M output.dir=out_op_s > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 2 $QS $M output.dir=out_op_p > /dev/null
        echo " 2 ranks vs serial, both from the openPMD file (expected: particles bit-identical; fields and beam log round-off):"
        python3 cmp_runs.py out_op_s out_op_p 1e-5 --exact axis,dumps --roundoff fields || true
    fi
    rm -rf out_op_*
}

sec30() {
    echo "== 30. beam particles of any charge and mass far from v = c; named particles; decay in flight =="
    # (a) 500 MeV muon (species = muon-, energy = 500 MeV) slipping through the linear wake of a weak driver
    $QS particles.in time.dt=$(q 2 4) time.steps=$(q 220 110) > /dev/null
    echo " (a) 500 MeV muon in a linear wake: gamma(xi), t(xi) of the Hamiltonian orbit; energy gain and dephasing time of linear theory:"
    python3 particles_check.py orbit out_part mu -1 206.7682830 linear 0.01 0.5 1.0 4.0 4 8.0
    # (b) antiproton and a C6+ ion (charge and mass as numbers) crossing a nonlinear wake and leaving the box
    $QS particles_strong.in time.dt=$(q 0.1 0.2) time.steps=$(q 500 250) > /dev/null
    echo " (b) antiproton (gamma 1.5) and C6+ (charge 6, mass 21874.66; gamma 1.2) crossing a nonlinear wake:"
    python3 particles_check.py exit out_part_s pbar -1 1836.15267343
    python3 particles_check.py exit out_part_s ion 6 21874.66
    # (c) two muons at the two sides of the trapping threshold D_0 = max (q/M) (psi - psi_0)
    $QS particles_strong.in "beams=driver mu_t mu_u" time.dt=250 time.steps=$(q 400 320) output.dir=out_part_t > /dev/null
    echo " (c) muons at the two sides of the trapping threshold (gamma_0 = 90 and 40):"
    python3 particles_check.py trap out_part_t mu_t -1 206.7682830
    python3 particles_check.py trap out_part_t mu_u -1 206.7682830
    # (d) decay in flight: surviving fraction vs exp(-t / (gamma tau))
    $QS decay.in pim.nparticles=$(q 100000 40000) > /dev/null
    echo " (d) decay in flight (pi- removed at random: default of the named particle; mu+ and a particle with its own lifetime: weights):"
    python3 particles_check.py decay out_decay pim 5 1e9 remove 2.6033e-8s
    python3 particles_check.py decay out_decay mup 20 1e9 weight 2.1969811e-6s
    python3 particles_check.py decay out_decay x 30 1e9 weight 300
    # (e) restart and MPI: the random numbers of the decay hash the particle state, not its index or rank
    export OMP_NUM_THREADS=1
    local M="decay.in time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp pim.nparticles=20000"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_dec_chk output.dir=out_dec_A > /dev/null
    $QS $M restart.from=out_dec_chk/chk_000004 output.dir=out_dec_B > /dev/null
    echo " (e) restart (expected: bit-identical):"
    python3 restart_check.py out_dec_A out_dec_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $QS $M output.dir=out_dec_S > /dev/null    # (the run with the checkpoint logs the decays of one more push)
        for P in 2 3; do
            $MPIRUN $P $QS $M output.dir=out_dec_P$P > /dev/null
            echo " $P ranks vs serial (expected: particles bit-identical, the same macro-particles decay):"
            python3 cmp_runs.py out_dec_S out_dec_P$P 1e-10 --exact axis,dumps --roundoff fields || true
        done
    fi
    unset OMP_NUM_THREADS
    rm -rf out_part out_part_s out_part_t out_decay out_dec_*
}

sec31() {
    echo "== 31. steps along z (time.variable = z): beams advance by ds, each particle by its time ds / v_z; plasma of the plane z = s =="
    export QUARZ_ZSTEP=1
    # (a) the muon of section 30 (a): the same Hamiltonian orbit, now with dz/ds_xi = v_z / (1 - v_z)
    $QS particles.in time.variable=z time.dt=$(q 2 4) time.steps=$(q 220 110) output.dir=out_z_part > /dev/null
    echo " (a) 500 MeV muon in a linear wake: gamma(xi), z(xi) of the Hamiltonian orbit; dephasing length:"
    python3 particles_check.py orbit out_z_part mu -1 206.7682830 linear 0.01 0.5 1.0 4.0 4 8.0
    # (b) antiproton and C6+ (v_z = 0.75 and 0.55) leaving the box
    $QS particles_strong.in time.variable=z time.dt=$(q 0.1 0.2) time.steps=$(q 400 200) output.dir=out_z_part_s > /dev/null
    echo " (b) antiproton (gamma 1.5) and C6+ (gamma 1.2) crossing a nonlinear wake (the time column is the plane position z):"
    python3 particles_check.py exit out_z_part_s pbar -1 1836.15267343
    python3 particles_check.py exit out_z_part_s ion 6 21874.66
    # (c) decay over the flight time z / v_z
    $QS decay.in time.variable=z pim.nparticles=$(q 100000 40000) output.dir=out_z_decay > /dev/null
    echo " (c) decay in flight vs exp(-z / (v_z gamma tau)):"
    python3 particles_check.py decay out_z_decay pim 5 1e9 remove 2.6033e-8s
    python3 particles_check.py decay out_z_decay mup 20 1e9 weight 2.1969811e-6s
    unset QUARZ_ZSTEP
    # (d) a fast witness (gamma = 1000): steps in z and in t agree to O(1/gamma^2) and O(angle^2)
    $QS gain.in time.steps=$(q 20 8) driver.nparticles=$(q 500000 100000) output.dir=out_z_gt > /dev/null
    $QS gain.in time.steps=$(q 20 8) driver.nparticles=$(q 500000 100000) time.variable=z output.dir=out_z_gz > /dev/null
    echo " (d) witness at gamma = 1000 in a blowout (section 4), steps in z vs steps in t:"
    python3 -c "
import sys; sys.path.insert(0,'../tools')
from quarz_read import read_beamlog
import numpy as np
a=read_beamlog('out_z_gt/beams.txt')['witness']; b=read_beamlog('out_z_gz/beams.txt')['witness']
dg=np.abs(b['gamma_mean']/a['gamma_mean']-1).max(); dr=np.abs(b['r_rms']/a['r_rms']-1).max(); dx=np.abs(b['xi_mean']-a['xi_mean']).max()
print('  max rel. difference of <gamma> %.1e, of r_rms %.1e; of <xi> %.1e (gain of gamma: %.2f)  %s' % (dg, dr, dx, a['gamma_mean'][-1]-a['gamma_mean'][0], 'OK' if dg < 1e-5 and dr < 1e-3 else 'FAIL'))"
    # (e) the plasma is the layer at the plane: the designed taper n(z) of benchmarks/muon_taper, unshifted
    mkdir -p out_z_taper
    python3 ../benchmarks/muon_taper/taper.py linear out_z_taper > /dev/null
    $QS out_z_taper/lin_zstep.in time.steps=$(q 60 30) output.every=$(q 20 15) output.dir=out_z_taper/out_lin_zstep > /dev/null
    echo " (e) tapered density for a slow witness (benchmarks/muon_taper), designed n(z) given as it is:"
    python3 ../benchmarks/muon_taper/taper.py check-linear out_z_taper $(q 20 15) | grep -A1 "zstep"
    # (f) restart and MPI
    export OMP_NUM_THREADS=1
    local M="decay.in time.variable=z time.steps=10 output.beam_every=5 output.every=5 beams.xi_shape=ngp pim.nparticles=20000"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_z_chk output.dir=out_z_A > /dev/null
    $QS $M restart.from=out_z_chk/chk_000004 output.dir=out_z_B > /dev/null
    echo " (f) restart (expected: bit-identical):"
    python3 restart_check.py out_z_A out_z_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $QS $M output.dir=out_z_S > /dev/null    # (the run with the checkpoint logs the decays of one more push)
        for P in 2 3; do
            $MPIRUN $P $QS $M output.dir=out_z_P$P > /dev/null
            echo " $P ranks vs serial (expected: particles bit-identical):"
            python3 cmp_runs.py out_z_S out_z_P$P 1e-10 --exact axis,dumps --roundoff fields || true
        done
    fi
    unset OMP_NUM_THREADS
    rm -rf out_z_*
}

sec32() {
    echo "== 32. decay products (pi -> mu nu, mu -> e nu nu): the decayed macro-particle becomes one daughter of the same weight =="
    local N=$(q 100000 40000) NM=$(q 200000 80000)
    $QS pion_decay.in pim.nparticles=$N pip.nparticles=$N > /dev/null
    echo " (a) pi -> mu nu, steps in time, mono-energetic pions (gamma = 5), stable muons: spectrum, angles, birth points, numbers:"
    python3 decay_products_check.py spectrum out_pidec pim pim_mu 5 1e9 -2
    echo " (b) the chain pi -> mu -> e (muon lifetime 400 / omega_p from product_lifetime): muon decays, populations:"
    python3 decay_products_check.py chain out_pidec pip pip_mu 5 1e9 400
    python3 muon_decay_check.py bateman out_pidec pip pip_mu pip_mu_e 5 1e9 400 1e-3
    $QS pion_decay.in pim.nparticles=$N pip.nparticles=$N pim.decay_products=off pip.decay_products=off output.dir=out_pidec_off > /dev/null
    python3 muon_decay_check.py off out_pidec out_pidec_off pim pip
    $QS pion_decay.in pim.nparticles=$N pip.nparticles=$N time.dt=10 time.steps=30 output.beam_every=30 output.dir=out_pidec_c > /dev/null
    echo " (b2) the chain with 5 times larger steps (dt = 10: more muons decay in the step of their birth):"
    python3 muon_decay_check.py bateman out_pidec_c pip pip_mu pip_mu_e 5 1e9 400 1e-3
    export QUARZ_ZSTEP=1
    $QS pion_decay.in time.variable=z pim.nparticles=$N pip.nparticles=$N output.dir=out_pidec_z > /dev/null
    echo " (c) the same with steps along z (time.variable = z):"
    python3 decay_products_check.py spectrum out_pidec_z pim pim_mu 5 1e9 -2
    python3 decay_products_check.py chain out_pidec_z pip pip_mu 5 1e9 400
    python3 muon_decay_check.py bateman out_pidec_z pip pip_mu pip_mu_e 5 1e9 400 1e-3
    unset QUARZ_ZSTEP
    # mu -> e nu nu: mono-energetic muons (gamma = 5, lifetime 4 / omega_p)
    $QS muon_decay.in mu.nparticles=$NM time.vz_min=-1 output.dir=out_mudec_all > /dev/null
    echo " (d) mu -> e nu nu, steps in time, all electrons kept (time.vz_min = -1): Michel spectrum, boosted spectrum, numbers:"
    python3 muon_decay_check.py michel out_mudec_all mu mu_e 5 4 -1
    $QS muon_decay.in mu.nparticles=$NM > /dev/null
    echo " (e) the same with the default time.vz_min = 1e-3 (electrons emitted backward in the lab are removed and counted):"
    python3 muon_decay_check.py michel out_mudec mu mu_e 5 4 1e-3
    $QS muon_decay.in mu.nparticles=$NM mu.decay_products=off output.dir=out_mudec_off > /dev/null
    python3 muon_decay_check.py off out_mudec out_mudec_off mu
    $QS muon_decay.in mu.nparticles=$NM time.dt=2 time.steps=10 output.beam_every=10 output.dir=out_mudec_c > /dev/null
    echo " (e2) survival curve with 8 times larger steps (dt = 2 = 0.1 gamma tau; a linearised probability would be off by 5 %):"
    python3 muon_decay_check.py michel out_mudec_c mu mu_e 5 4 1e-3
    export QUARZ_ZSTEP=1
    $QS muon_decay.in mu.nparticles=$NM time.variable=z time.vz_min=0.8 output.dir=out_mudec_z > /dev/null
    echo " (f) steps along z, time.vz_min = 0.8:"
    python3 muon_decay_check.py michel out_mudec_z mu mu_e 5 4 0.8
    unset QUARZ_ZSTEP
    # (g) restart and MPI: pions, muons and electrons cross the rank boundary of the 2-rank run at xi = -10
    export OMP_NUM_THREADS=1
    local M="pion_decay.in time.steps=10 time.dt=8 output.beam_every=5 output.every=5 beams.xi_shape=ngp pim.nparticles=20000 pip.nparticles=20000 pim.xi0=-9.5 pip.xi0=-9.5 pip.product_lifetime=40"
    $QS $M checkpoint.every=4 checkpoint.keep=0 checkpoint.dir=out_pid_chk output.dir=out_pid_A > /dev/null
    $QS $M restart.from=out_pid_chk/chk_000004 output.dir=out_pid_B > /dev/null
    echo " (g) chain pi -> mu -> e: restart (expected: bit-identical):"
    python3 restart_check.py out_pid_A out_pid_B 0 || true
    if [ -n "$MPIRUN" ]; then
        $QS $M output.dir=out_pid_S > /dev/null    # (the run with the checkpoint logs the decays of one more push)
        for P in 2 3; do
            $MPIRUN $P $QS $M output.dir=out_pid_P$P > /dev/null
            echo " $P ranks vs serial (expected: particles bit-identical, the same parents decay into the same products):"
            python3 cmp_runs.py out_pid_S out_pid_P$P 1e-10 --exact axis,dumps --roundoff fields || true
        done
        $QS $M time.variable=z output.dir=out_pid_zA > /dev/null
        $MPIRUN 2 $QS $M time.variable=z output.dir=out_pid_zP > /dev/null
        echo " 2 ranks vs serial, steps along z:"
        python3 cmp_runs.py out_pid_zA out_pid_zP 1e-10 --exact axis,dumps --roundoff fields || true
    fi
    unset OMP_NUM_THREADS
    rm -rf out_pidec out_pidec_z out_pidec_off out_pidec_c out_mudec out_mudec_c out_mudec_all out_mudec_off out_mudec_z out_pid_*
}

sec33() {
    echo "== 33. azimuthal modes m = 0 .. M: linear wake of a displaced driver vs the Green's function of every mode =="
    # quick mode: the first 8 plasma periods of the box (the head of the wake), no macro-particle run
    local X="xi.min=-$(q 16 8)"
    $QS modes.in $X output.dir=out_modes_u > /dev/null
    python3 check_modes.py out_modes_u "uniform dr = 0.01, analytic driver, M = 3" 0.5 37
    $QS modes.in $X output.dir=out_modes_s grid.type=regions "grid.regions=0.3:0.002 2:0.02 8:0.05" grid.max_ratio=1.05 > /dev/null
    python3 check_modes.py out_modes_s "stretched 0.002 -> 0.05, analytic, M = 3" 0.5 37
    if [ "$QUICK" = 0 ]; then
        $QS modes.in output.dir=out_modes_p driver.analytic=0 driver.rigid=1 driver.nparticles=4000000 driver.cut=6 > /dev/null
        python3 check_modes.py out_modes_p "uniform, macro-particles, M = 3 (sampling noise)" 0.5 37
        $QS modes.in output.dir=out_modes_u5 grid.m_max=5 > /dev/null
        python3 check_modes.py out_modes_u5 "uniform, analytic, M = 5" 0.5 37
    fi
    # M = 3 with plasma particles: 3 MPI ranks vs serial, restart (serial and on 3 ranks) vs the uninterrupted run
    if [ -n "$MPIRUN" ]; then
        export OMP_NUM_THREADS=1
        local H="../examples/hosing.in grid.m_max=3 electrons.ntheta=16 time.steps=6 output.every=3 output.beam_every=3 driver.nparticles=$(q 40000 10000) xi.min=-6 beams.xi_shape=ngp"
        $QS $H checkpoint.every=3 checkpoint.keep=0 checkpoint.dir=out_modes_chk output.dir=out_modes_A > /dev/null
        $MPIRUN 3 $QS $H output.dir=out_modes_p3 > /dev/null
        echo " hosing deck, M = 3, 3 ranks vs serial (expected: fields and particles 0, reduced diagnostics round-off):"
        python3 cmp_runs.py out_modes_A out_modes_p3 1e-6 || true
        $QS $H restart.from=out_modes_chk/chk_000003 output.dir=out_modes_B > /dev/null
        python3 restart_check.py out_modes_A out_modes_B 0 || true
        $MPIRUN 3 $QS $H restart.from=out_modes_chk/chk_000003 output.dir=out_modes_B3 > /dev/null
        python3 restart_check.py out_modes_A out_modes_B3 1e-10 || true
    fi
    rm -rf out_modes_*
}

sec34() {
    echo "== 34. hosing of a long weak beam (linear regime): QUARZ M = 1, 2 vs the independent linear 3D model =="
    # dt = 10 (deck), t = 2000 (quick: 800); beam with 8 rotated copies (no sampling noise in m = 1 .. 7)
    local ST=$(q 200 80)
    python3 hose_linear.py gen out_hose_beam.bin > /dev/null
    for m in 1 2; do
        $QS hose_linear.in grid.m_max=$m driver.file=out_hose_beam.bin time.steps=$ST output.dir=out_hose_q$m > /dev/null
    done
    python3 hose_linear.py run out_hose_beam.bin out_hose_ref.npz 10 $ST 40 > /dev/null
    for m in 1 2; do python3 hose_linear.py cmp out_hose_ref.npz out_hose_q$m "QUARZ M = $m"; done
    rm -rf out_hose_*
}

sec35() {
    echo "== 35. hosing of a thin matched top-hat (KV) beam (linear regime): QUARZ vs the closed analytic centroid equations =="
    # quiet (Sobol) beam, radius a = 0.03, tilt 2e-4, 8.4e6 particles (fewer: sampling noise); full: dt = 5 to t = 2000; quick: dt = 10 to t = 1200
    local P="0.02 0.03 4 -12 -24 2e-4 1000"
    python3 hose_theory.py gen out_hth_beam.bin $P 6400000 > /dev/null
    $QS hose_theory.in driver.file=out_hth_beam.bin time.dt=$(q 5 10) time.steps=$(q 400 120) \
        output.beam_every=$(q 80 40) output.dir=out_hth_q > /dev/null
    python3 hose_theory.py run out_hth_ref.npz 400 $(q 5 3) $P > /dev/null
    python3 hose_linear.py cmp out_hth_ref.npz out_hth_q "QUARZ M = 1 (dt = $(q 5 10))"
    rm -rf out_hth_*
}

sec36() {
    echo "== 36. laser envelope with azimuthal modes (laser.m_max): offset and tilted pulses and combs vs analytic results =="
    local VAC="laser.x0=0.5 laser.y0=-0.3 laser.angle_x=0.01 laser.angle_y=0.005"
    local LV=$(q 8 5)
    $QS laser_vacuum.in grid.m_max=$LV laser.m_max=$LV $VAC output.dir=out_lm_vac > /dev/null
    echo " offset, tilted Gaussian in vacuum through the focus (laser.m_max = $LV): centroid, spot and peak vs the paraxial beam:"
    python3 laser_modes_check.py vacuum out_lm_vac 20 2 40 0.1 0.5 -0.3 0.01 0.005
    $QS laser_vacuum.in grid.m_max=2 laser.m_max=2 output.dir=out_lm_c2 > /dev/null
    $QS laser_vacuum.in output.dir=out_lm_c0 > /dev/null
    python3 -c "
import numpy as np; a = np.loadtxt('out_lm_c2/laser.txt'); b = np.loadtxt('out_lm_c0/laser.txt')
print(' centred pulse, laser.m_max = 2 vs the m = 0 envelope: a_max, w_rms, energy within %.1e, centroid %.1e' % (max(np.abs(a[:, i] / b[:, i] - 1).max() for i in (2, 3, 6)), np.abs(a[:, 7:9]).max()))"
    local LC=$(q 4 2)
    $QS laser_channel.in grid.m_max=$LC laser.m_max=$LC laser.x0=1 time.dt=$(q 5 10) time.steps=$(q 60 30) output.dir=out_lm_ch > /dev/null
    echo " pulse offset by x0 = 1 in the matched parabolic channel (laser.m_max = $LC): centroid vs x0 cos(2t/(k0 w0^2)) and vs the"
    echo " exact Ehrenfest result of the envelope model (xi-spectrum average, Crank-Nicolson at this dt):"
    python3 laser_modes_check.py channel out_lm_ch 10 3 1 $(q 5 10) 2
    local B="laser_vacuum.in laser.a0=0.5 laser.focus=0 time.steps=20 beams=w w.n0=1e-6 w.sigma_r=0.3 w.sigma_xi=1 w.xi0=-5 w.gamma=20 w.nparticles=20000 w.nsym=4 output.every=0"
    $QS $B grid.m_max=1 w.x0=0.5 output.dir=out_lm_bA > /dev/null
    $QS $B grid.m_max=4 laser.m_max=4 laser.x0=-0.5 output.dir=out_lm_bB > /dev/null
    echo " ponderomotive push of a gamma = 20 beam: laser at x0 = -0.5 (modes), beam on the axis vs centred laser (m = 0), beam at +0.5:"
    python3 -c "
import numpy as np
a = np.loadtxt('out_lm_bA/beams.txt', usecols=(12, 6, 15, 16)); b = np.loadtxt('out_lm_bB/beams.txt', usecols=(12, 6, 15, 16))
da, db = a[-1, 0] - a[0, 0], b[-1, 0] - b[0, 0]
print('  beam displacement %.5e vs %.5e (rel. diff %.1e); gamma %.1e, sigma_x %.1e, sigma_y %.1e' % (db, da, abs(db / da - 1),
      *[np.abs(b[:, i] / a[:, i] - 1).max() for i in (1, 2, 3)]))"
    $QS laser_linear.in grid.m_max=8 laser.m_max=4 laser.x0=1 laser.y0=0.5 electrons.ppc=$(q 4 2) output.dir=out_lm_lin > /dev/null
    echo " linear wake of the pulse at (x0, y0) = (1, 0.5) (laser.m_max = 4, grid.m_max = 8) vs the local linear theory:"
    python3 laser_modes_check.py linear out_lm_lin 0.05 3 1.4142135623730951 -4 1 0.5
    local LCC=$(q 3 2)
    local CC="laser.x0=0.5 laser.y0=-0.3 laser.angle_x=0.004 laser.angle_y=0.002"
    $QS comb_channel.in grid.m_max=$LCC laser.m_max=$LCC $CC time.dt=$(q 4 10) time.steps=$(q 75 30) output.dir=out_lm_cc > /dev/null
    echo " comb of three lines (LG_0, LG_1, LG_2 at k0 - 1, k0, k0 + 1), offset (0.5, -0.3) and tilted (0.004, 0.002) in the"
    echo " matched channel (laser.m_max = $LCC): centroid vs the Hermite-Gauss eigenmodes of every line, exact in t and Crank-Nicolson:"
    python3 laser_modes_check.py comb out_lm_cc 10 3 0.5 -0.3 0.004 0.002 12 -1:0:0.02 0:1:0.015 1:2:0.01
    $QS comb_channel.in time.dt=4 time.steps=10 output.dir=out_lm_cc0 > /dev/null
    $QS comb_channel.in time.dt=4 time.steps=10 grid.m_max=2 laser.m_max=2 laser.x0=0 output.dir=out_lm_cc2 > /dev/null
    python3 -c "
import numpy as np; a = np.loadtxt('out_lm_cc2/laser.txt'); b = np.loadtxt('out_lm_cc0/laser.txt')
print(' centred comb sampled into laser.m_max = 2 (laser.x0 = 0) vs the m = 0 comb: a_max, w_rms, energy within %.1e, centroid %.1e' % (max(np.abs(a[:, i] / b[:, i] - 1).max() for i in (2, 3, 6)), np.abs(a[:, 7:9]).max()))"
    rm -rf out_lm_*
}

sec37() {
    echo "== 37. planar geometry (x, xi): slab wakes, HG modes, a periodic lattice =="
    local L="linear.in grid.geometry=planar driver.analytic=1 driver.n0=0.0001 output.fields=all"
    echo " linear wake of a weak Gaussian sheet beam (n_b = 1e-4) vs the Green's function of (d^2/dx^2 - 1) psi = dn:"
    $QS $L grid.x_boundary=symmetric output.dir=out_pl_sym > /dev/null
    echo "  symmetric box [0, 8]:"; NB=0.0001 python3 planar_check.py beam out_pl_sym wall 8
    $QS $L grid.x_boundary=symmetric grid.type=regions "grid.regions=0.5:0.004 2:0.01 8:0.05" output.dir=out_pl_str > /dev/null
    echo "  symmetric box, stretched grid 0.004 -> 0.05:"; NB=0.0001 python3 planar_check.py beam out_pl_str wall 8
    $QS $L grid.x_boundary=wall output.dir=out_pl_wall > /dev/null
    echo "  walls at x = -8, 8:"; NB=0.0001 python3 planar_check.py beam out_pl_wall wall 8
    $QS $L grid.x_boundary=periodic output.dir=out_pl_per > /dev/null
    echo "  periodic, period 16 (the k_x = 0 part from <E_z>):"; NB=0.0001 python3 planar_check.py beam out_pl_per periodic 8
    $QS $L grid.x_boundary=wall driver.x0=1 "beams=driver pos" pos.analytic=1 pos.n0=0.0001 pos.x0=-1 pos.charge=1 \
        pos.sigma_r=0.5 pos.sigma_xi=1 pos.xi0=-4 pos.gamma=20000 output.dir=out_pl_odd > /dev/null
    echo "  odd driver (electron sheet at x = 1, positron sheet at x = -1), walls:"; NB=0.0001 python3 planar_check.py beam out_pl_odd wall 8 1 1
    $QS planar_laser.in grid.dr=$(q 0.01 0.02) output.dir=out_pl_las > /dev/null
    echo " linear wake of a laser sheet, comb HG_0 (omega0) + HG_1 (omega0 - omega_p), odd beat, a = 0.01, vs (d^2/dxi^2 + 1) psi = <a^2>/2 at every x:"
    python3 planar_check.py laser out_pl_las 0 1 -1 2
    $QS laser_linear.in grid.geometry=planar grid.x_boundary=periodic grid.rmax=1 grid.dr=0.1 laser.w0=1e6 laser.a0=1.5 output.dir=out_pl_1d > /dev/null
    echo " periodic box, uniform laser (1D limit) vs the nonlinear 1D wake equation:"; python3 planar_check.py onedim out_pl_1d 1.5 1.414
    $QS planar_hg.in output.dir=out_pl_hg > out_pl_hg.log
    echo " comb lines in HG_0, HG_1, HG_2 (matched slab):"; python3 planar_check.py hginit out_pl_hg
    local W="laser.comb_a=1e-4 1e-4" D="laser.comb_dw=-1 1" P="laser.comb_p=0 2" T="time.steps=$(q 40 20) output.every=$(q 4 2)"
    echo " two weak lines HG_0 (omega0 - omega_p), HG_2 (omega0 + omega_p): phase rates and beat slip vs the discrete dispersion relation:"
    for s in trapezoid bdf2; do
        $QS planar_hg.in laser.xi_scheme=$s "$W" "$D" "$P" $T output.dir=out_pl_slab_$s > out_pl_slab_$s.log
        python3 planar_check.py drift out_pl_slab_$s 13.23 4 9.2 0.15707963267948966 $s -1 0 1 2
        $QS planar_hg.in laser.xi_scheme=$s "$W" "$D" "$P" $T grid.x_boundary=periodic grid.rmax=20 my_constants.M=1 my_constants.Lam=40 \
            "plasma.density(x,y,z)=1 + M*sin(pi*x/Lam)^2" laser.w0=5.046 output.dir=out_pl_lat_$s > out_pl_lat_$s.log
        python3 planar_check.py drift out_pl_lat_$s 13.23 5.046 9.2 0.15707963267948966 $s -1 0 1 2 lattice 1 40
    done
    echo " (lattice: periodic box of one period, n = 1 + sin^2(pi x/40); eigenvalues of -u'' + n u from a fine finite-difference solve)"
    local M="laser_linear.in grid.geometry=planar grid.x_boundary=periodic grid.rmax=6 grid.dr=0.05 laser.a0=1 laser.w0=2 time.dt=5 time.steps=$(q 3 2) beams.xi_shape=ngp"
    if [ -n "$MPIRUN" ]; then
        OMP_NUM_THREADS=1 $QS $M output.dir=out_pl_mp1 > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 3 $QS $M output.dir=out_pl_mp3 > /dev/null 2>&1
        echo " periodic box with a laser (a0 = 1), 3 MPI ranks vs serial:"; python3 cmp_runs.py out_pl_mp1 out_pl_mp3 0 --exact axis,fields,beamlog 2>/dev/null
    fi
    local C="$M beams=w w.n0=0.01 w.sigma_r=0.3 w.sigma_xi=0.3 w.xi0=-10 w.gamma=20 w.nparticles=20000 w.emit_n=0.1 time.steps=4 checkpoint.every=2 checkpoint.keep=0"
    OMP_NUM_THREADS=1 $QS $C output.dir=out_pl_rsA > /dev/null
    OMP_NUM_THREADS=1 $QS $C output.dir=out_pl_rsB restart.from=out_pl_rsA/checkpoints/chk_000002 > /dev/null
    echo " restart (periodic box, laser, particle witness), serial:"; python3 restart_check.py out_pl_rsA out_pl_rsB 0 || true
    rm -rf out_pl_* out_pl_*.log
}

sec38() {
    echo "== 38. geometry xyz (x, y, xi): planar grid in x, Fourier modes in y =="
    local U="grid.dr=0.1 xi.step=0.05 grid.Ly=8 grid.ny=16 driver.y_profile=uniform driver.n0=2 xi.min=-9"
    echo " driver uniform in y (n_b = 2, blowout) vs grid.geometry = planar, every field at every y:"
    grep -v "grid.Ly\|grid.ny\|ppc_y\|sigma_y\|laser.wy" xyz_beam.in > out_3d_beam.in; grep -v "grid.Ly\|grid.ny\|ppc_y\|laser.wy" xyz_laser.in > out_3d_laser.in
    $QS out_3d_beam.in grid.geometry=planar grid.dr=0.1 xi.step=0.05 driver.n0=2 xi.min=-9 output.dir=out_3d_up > /dev/null
    $QS xyz_beam.in $U output.dir=out_3d_ux > /dev/null; python3 xyz_check.py uniform out_3d_up out_3d_ux 0
    local UL="grid.dr=0.1 laser.a0=1 time.steps=2 output.every=2"
    echo " laser uniform in y (a0 = 1), after 2 steps, vs planar:"
    $QS out_3d_laser.in grid.geometry=planar $UL output.dir=out_3d_lp > /dev/null
    $QS xyz_laser.in $UL grid.Ly=8 grid.ny=16 laser.wy=0 output.dir=out_3d_lx > /dev/null; python3 xyz_check.py uniform out_3d_lp out_3d_lx 2
    local S="nb=1e-4 sx=0.5 sxi=1 s0=4"
    echo " linear wake of an elliptic Gaussian bunch (sigma_x = 0.5, sigma_y = 1.5, n_b = 1e-4) vs linear theory:"
    for d in $(q "0.1:0.04 0.05:0.02" ""); do
        $QS xyz_beam.in grid.dr=${d%:*} xi.step=${d#*:} output.dir=out_3d_l > /dev/null; echo "  dx = ${d%:*}, dxi = ${d#*:}:"; python3 xyz_check.py linear out_3d_l 8 $S sy=1.5
    done
    $QS xyz_beam.in grid.dr=0.1 xi.step=0.04 driver.x0=1 driver.y0=-3 output.dir=out_3d_lo > /dev/null
    echo "  bunch centred at x = 1, y = -3:"; python3 xyz_check.py linear out_3d_lo 8 $S sy=1.5 x0=1 y0=-3
    local F="grid.Ly=160 grid.ny=32 driver.sigma_y=20 xi.step=$(q 0.02 0.04) grid.type=regions grid.max_ratio=1.05"; local G="grid.regions=1.5:$(q 0.015 0.03) 8:0.15"
    echo " flat bunch (sigma_y = 20), stretched x grid 0.015 -> 0.15 (quick 0.03 -> 0.15), vs linear theory; plane y = 0 vs planar for sigma_y = 20 and 40 (difference ~ 1/sigma_y^2):"
    $QS xyz_beam.in $F "$G" output.dir=out_3d_f > /dev/null; python3 xyz_check.py linear out_3d_f 8 $S sy=20
    $QS out_3d_beam.in grid.geometry=planar grid.type=regions grid.max_ratio=1.05 "$G" xi.step=$(q 0.02 0.04) output.dir=out_3d_fp > /dev/null; python3 xyz_check.py limit out_3d_f out_3d_fp
    $QS xyz_beam.in $F "$G" grid.Ly=320 driver.sigma_y=40 output.dir=out_3d_f4 > /dev/null; python3 xyz_check.py limit out_3d_f4 out_3d_fp
    echo " symmetric half box vs the box with two walls (n_b = 1):"
    for b in wall symmetric; do $QS xyz_beam.in driver.n0=1 grid.dr=0.1 xi.step=$(q 0.04 0.08) grid.x_boundary=$b output.dir=out_3d_$b > /dev/null; done
    python3 xyz_check.py half out_3d_wall out_3d_symmetric
    echo " round drivers vs RZ (m = 0, twice finer): laser a0 = 1.5 (w0 = 2) with passive test particles, $(q 20 5) steps of 2:"
    local B="beams=w w.profile=file w.file=xyz_testp.txt w.passive=1 output.beam_every=$(q 20 5) output.every=$(q 20 5) time.steps=$(q 20 5)"
    grep -v "grid.geometry\|x_boundary" out_3d_laser.in > out_3d_rz.in
    $QS out_3d_rz.in $B electrons.ppc=4 grid.dr=0.05 xi.step=$(q 0.05 0.1) output.dir=out_3d_rr > /dev/null
    $QS xyz_laser.in $B grid.dr=$(q 0.1 0.15) xi.step=$(q 0.05 0.1) grid.ny=$(q 96 64) output.dir=out_3d_rx > /dev/null
    for n in 0 $(q 20 5); do python3 xyz_check.py round out_3d_rx out_3d_rr 4 7.5 $n; done; python3 xyz_check.py particles out_3d_rr out_3d_rx $(q 20 5)
    local N="driver.n0=10 driver.xi0=-3 xi.min=-11"
    echo " strong blowout, narrow round bunch (n_b = 10, sigma_r = 0.3), before the closure of the bubble:"
    $QS linear.in xi.convention=z-t grid.type=uniform grid.rmax=8 xi.max=0 driver.analytic=1 $N driver.sigma_r=0.3 driver.sigma_xi=1 driver.gamma=20000 \
        grid.dr=0.02 electrons.ppc=4 xi.step=$(q 0.01 0.02) output.fields=all output.dir=out_3d_sr > /dev/null
    $QS xyz_beam.in $N driver.sigma_x=0.3 driver.sigma_y=0.3 grid.Ly=$(q 16 10) grid.dr=0.1 grid.ny=$(q 160 80) xi.step=$(q 0.02 0.04) output.dir=out_3d_s > /dev/null
    python3 xyz_check.py round out_3d_s out_3d_sr 3 5
    echo " vacuum diffraction of an elliptic pulse (w_x = 2, w_y = 3, k0 = 20) vs the exact solution:"
    $QS xyz_laser.in laser.w0=2 laser.wy=3 grid.rmax=14 grid.Ly=30 grid.ny=64 laser.a0=0.1 electrons.density=1e-9 electrons.ppc=1 time.dt=$(q 2 4) time.steps=$(q 20 10) \
        output.every=$(q 20 10) output.fields=a grid.dr=$(q 0.1 0.2) xi.step=$(q 0.05 0.1) output.dir=out_3d_v > /dev/null
    python3 xyz_check.py vacuum out_3d_v $(q 20 10) 20 2 3 1.5 -4 0.1 $(q 2 4)
    echo " self-focusing of a 1 % ripple in y of a guided laser sheet (a0 = 1), number of modes K = 5, 10$(q ", 21" ""):"
    for n in $(q "16 32 64" "16 32"); do
        $QS xyz_laser.in grid.rmax=16 grid.dr=0.4 grid.Ly=12 my_constants.X=8 electrons.ppc=2 laser.a0=1 laser.w0=4 laser.wy=0 laser.L0=3 laser.xi0=-7 xi.min=-14 xi.step=0.1 \
            time.dt=5 time.steps=$(q 40 10) output.every=10 output.fields=a "plasma.density(x,y,z)=1 + x^2/X^2" "laser.y_profile(y)=1 + 0.01*cos(2*pi*y/12)" grid.ny=$n output.dir=out_3d_g$n > /dev/null
    done
    python3 xyz_check.py growth out_3d_g16 out_3d_g32 $(q out_3d_g64 "")
    echo " free drift of a macro-particle bunch (emittance_x = 1, emittance_y = 5) vs sigma^2 = sigma_0^2 + (eps t / (gamma sigma_0))^2; Gaussian and flat top in y:"
    for y in "w.sigma_y=2" "w.y_profile=flattop w.length_y=6 w.edge_y=0.5"; do
        $QS xyz_beam.in grid.dr=0.2 grid.ny=16 xi.min=-8 xi.step=0.1 beams=w w.n0=1e-7 w.sigma_x=0.5 $y w.sigma_xi=1 w.xi0=-4 w.gamma=100 w.emittance_x=1 w.emittance_y=5 \
            w.nparticles=$(q 1000000 100000) time.dt=5 time.steps=12 output.every=0 output.dir=out_3d_d > /dev/null; python3 xyz_check.py drift out_3d_d 100
    done
    local M="xyz_laser.in laser.a0=1 grid.dr=0.3 grid.ny=32 xi.step=0.1 output.every=1"
    if [ -n "$MPIRUN" ]; then
        OMP_NUM_THREADS=1 $QS $M time.steps=2 output.dir=out_3d_m1 > /dev/null
        OMP_NUM_THREADS=1 $MPIRUN 3 $QS $M time.steps=2 output.dir=out_3d_m3 > /dev/null 2>&1
        echo " laser (a0 = 1), 3 MPI ranks vs serial:"; python3 cmp_runs.py out_3d_m1 out_3d_m3 1e-8 --exact axis,fields 2>/dev/null
    fi
    local C="$M beams=w w.n0=0.05 w.sigma_x=0.3 w.sigma_y=0.6 w.sigma_xi=0.3 w.xi0=-7 w.gamma=20 w.emittance_x=0.1 w.nparticles=20000 time.steps=4 checkpoint.every=2 checkpoint.keep=0"
    OMP_NUM_THREADS=1 $QS $C output.dir=out_3d_rsA > /dev/null
    OMP_NUM_THREADS=1 $QS $C output.dir=out_3d_rsB restart.from=out_3d_rsA/checkpoints/chk_000002 > /dev/null
    echo " restart (laser, particle witness), serial:"; python3 restart_check.py out_3d_rsA out_3d_rsB 0 || true
    rm -rf out_3d_*
}

sec39() {
    echo "== 39. geometry xyz: ionization, scattering, trapping, LASY files (openPMD output: section 10) =="
    grep -v "grid.Ly\|grid.ny\|ppc_y\|sigma_y\|laser.wy" xyz_beam.in > out_3i_beam.in
    grep -v "laser.a0\|laser.w\|laser.L0\|laser.k0" xyz_laser.in > out_3i_file.in; grep -v "grid.geometry\|x_boundary\|grid.Ly\|grid.ny\|ppc_y" out_3i_file.in > out_3i_filerz.in
    echo " no plasma, off-centre bunch between two walls: y-averaged E_x vs the exact field between two plates (planar; xyz):"
    grep -v "grid.Ly\|grid.ny\|ppc_y\|sigma_y\|gas" xyz_ion.in > out_3i_evp.in; grep -v "gas" xyz_ion.in > out_3i_ev3.in
    local E="plasma.species=electrons driver.x0=0.7 grid.dr=0.05 xi.step=0.05"
    $QS out_3i_evp.in grid.geometry=planar $E output.dir=out_3i_ep > /dev/null; python3 xyz_ion_check.py empty out_3i_ep 25 0.4 0.7 1 -3
    $QS out_3i_ev3.in $E grid.ny=40 output.dir=out_3i_e3 > /dev/null; python3 xyz_ion_check.py empty out_3i_e3 25 0.4 0.7 1 -3 0.9 10
    echo " field (ADK) ionization of He by an elliptic bunch vs an independent ADK in the stored fields:"
    $QS xyz_ion.in grid.dr=$(q 0.05 0.1) grid.ny=$(q 80 40) xi.step=$(q 0.01 0.02) output.dir=out_3i_adk > /dev/null; python3 xyz_ion_check.py adk out_3i_adk 1e17 4 He 1e-4
    echo " laser ionization of N (a0 = 0.1, wide spot, polarization at 0.5 rad to x) vs cycle-resolved ADK and test particles:"
    $QS ion_laser.in grid.geometry=xyz grid.x_boundary=wall grid.Ly=4 grid.ny=16 grid.dr=0.1 xi.step=0.04 gas.ppc=$(q 4 2) gas.ppc_y=2 laser.wy=0 laser.pol_angle=0.5 gas.ionization.born_dump=1 output.dir=out_3i_las > /dev/null
    python3 xyz_ion_check.py laser out_3i_las 1e17 132 0.1 3 -10 1e-6 0.5
    local I="xyz_ion.in units.n0_cm3=1e15 gas.element=Ar gas.density=1e-3 gas.ppc=2 gas.ionization.quiet=1 gas.ionization.field=0 gas.ionization.impact=1 gas.ionization.nsplit=20000 xi.min=-100 xi.step=$(q 0.5 1)
        driver.charge=1 driver.mass=1836.15 driver.n0=10 driver.sigma_x=1 driver.sigma_y=1.5 driver.sigma_xi=15 driver.xi0=-50 driver.gamma=427 grid.rmax=5 grid.dr=$(q 0.1 0.2) grid.Ly=16 grid.ny=$(q 80 40)"
    local C="1e15 4.22:37.93 10 1 1.5 15 -50 427 1e-3"
    echo " beam impact ionization of Ar (elliptic 400 GeV proton bunch) vs 1 - exp(-sigma int n_b): rigid Gaussian, flat top in y, macro-particles (cut at 3 sigma: charge -0.8 %):"
    $QS $I output.dir=out_3i_i1 > /dev/null; python3 xyz_ion_check.py impact out_3i_i1 $C
    $QS $I driver.y_profile=flattop driver.length_y=6 driver.edge_y=0.5 output.dir=out_3i_i2 > /dev/null; python3 xyz_ion_check.py impact out_3i_i2 $C 6 0.5
    $QS $I driver.analytic=0 driver.rigid=1 driver.nparticles=$(q 4000000 500000) output.dir=out_3i_i3 > /dev/null; python3 xyz_ion_check.py impact out_3i_i3 $C
    echo " electron-impact ionization of Xe by mono-energetic electrons vs Lotz's formula (as section 23a):"
    $QS eimpact.in grid.geometry=xyz grid.x_boundary=wall grid.Ly=3 grid.ny=12 grid.dr=0.25 ea.ppc=1 eb.ppc=1 ea.ppc_y=1 eb.ppc_y=1 xe.ppc=2 xe.ppc_y=2 ea.tail_dump=0 eb.tail_dump=0 xe.ionization.born_dump=0 \
        output.dir=out_3i_ei > /dev/null; python3 eimpact_check.py rate out_3i_ei 1e16 0.0198 0.0005 0.0005 Xe:1e-4:0
    local L="ion_loss.in grid.geometry=xyz grid.x_boundary=wall grid.rmax=12 grid.dr=$(q 0.3 0.4) grid.Ly=24 grid.ny=48 laser.w0=4 laser.wy=5 time.steps=$(q 20 8) xi.step=$(q 0.05 0.1) gas.ppc=2 gas.ppc_y=1"
    echo " ionization losses of an elliptic pulse (H, a0 = 0.012): laser energy vs the sum over the born electrons:"
    $QS $L output.dir=out_3i_on > /dev/null; $QS $L laser.ionization_losses=0 output.dir=out_3i_off > /dev/null; python3 xyz_ion_check.py loss out_3i_on out_3i_off 13.598 20 2 0.03
    echo " Coulomb scattering in a plasma slab |y| < 4 (n = 0 at the ends of the period) vs planar, uniform plasma (statistical error ~ 1 %):"
    local W="beams=w w.n0=1e-7 w.sigma_x=0.3 w.sigma_xi=0.5 w.xi0=-2 w.gamma=100 w.nparticles=$(q 40000 20000) units.n0_cm3=1e17 scattering.factor=1e4 xi.min=-4 xi.step=0.1 grid.dr=0.2 time.dt=1 time.steps=10 output.every=10 output.beam_every=10"
    $QS out_3i_beam.in grid.geometry=planar $W output.dir=out_3i_sp > /dev/null
    $QS xyz_beam.in $W w.sigma_y=0.5 grid.Ly=16 grid.ny=32 "plasma.density(x,y,z)=0.5*(tanh((y+4)/0.5)-tanh((y-4)/0.5))" output.dir=out_3i_sx > /dev/null; python3 xyz_ion_check.py scatter out_3i_sp out_3i_sx
    echo " trapping: plasma electrons beyond gamma/Delta = 3, wake uniform in y vs planar (one row in y = the planar particles):"
    local U="driver.n0=1.5 xi.min=-14 grid.dr=0.05 xi.step=$(q 0.02 0.04) electrons.trap=1 electrons_trapped.passive=1 pusher.max_qsa_factor=3 time.dt=1 time.steps=1 output.every=1 output.beam_every=1"
    $QS out_3i_beam.in $U grid.geometry=planar output.dir=out_3i_up > /dev/null; $QS xyz_beam.in $U driver.y_profile=uniform grid.Ly=4 grid.ny=16 output.dir=out_3i_ux > /dev/null
    python3 xyz_ion_check.py uniform out_3i_up out_3i_ux 1 electrons_trapped 4
    echo " ionization injection (trap.in, round driver and laser), $(q 10 4) steps, vs RZ:"
    local T="time.steps=$(q 10 4) output.every=$(q 10 4) output.beam_every=$(q 10 4)"
    $QS trap.in $T output.dir=out_3i_tr > /dev/null; $QS xyz_trap.in $T $(q "grid.ny=128" "grid.ny=96 he.ppc_y=1") output.dir=out_3i_tx > /dev/null
    python3 xyz_ion_check.py trap out_3i_tx $(q 10 4) hel_trapped; python3 xyz_ion_check.py charge out_3i_tr out_3i_tx $(q 10 4) hel_trapped
    if python3 ../tools/make_lasy_gaussian.py out_3i_t.h5 20 2 1.5 0.1 2> /dev/null && python3 ../tools/make_lasy_gaussian.py out_3i_c.h5 20 2 1.5 0.1 1e17 cartesian 2> /dev/null; then
        local V="units.n0_cm3=1e17 laser.file_z=40 grid.rmax=14 electrons.density=0.01 xi.step=$(q 0.05 0.1) time.dt=4 time.steps=$(q 10 0) output.every=10"
        if $QS out_3i_filerz.in $V grid.dr=0.05 laser.file=out_3i_t.h5 output.dir=out_3i_fr > /dev/null 2>&1; then
            echo " a round pulse from a LASY file (one Rayleigh length before its focus), thetaMode and cartesian file, vs RZ:"
            for f in t c; do
                $QS out_3i_file.in $V $([ $f = c ] && echo time.steps=0) grid.Ly=28 grid.ny=80 grid.dr=0.2 laser.file=out_3i_$f.h5 output.dir=out_3i_f$f > /dev/null; python3 xyz_check.py round out_3i_f$f out_3i_fr 6 8 0
            done
            [ "$QUICK" = 0 ] && python3 xyz_check.py round out_3i_ft out_3i_fr 6 8 10
        else echo " LASY files: skipped (a build without HDF5)"; fi
    else echo " LASY files: skipped (no h5py)"; fi
    local M="xyz_trap.in grid.ny=32 grid.Ly=6 grid.regions=4:0.15 xi.step=0.1 beams.xi_shape=ngp hel_trapped.passive=0 he.density=0.01 he.ionization.impact=1 time.steps=4 output.every=2 output.beam_every=2"
    OMP_NUM_THREADS=1 $QS $M checkpoint.every=2 checkpoint.keep=0 output.dir=out_3i_rA > /dev/null
    OMP_NUM_THREADS=1 $QS $M checkpoint.every=2 checkpoint.keep=0 restart.from=out_3i_rA/checkpoints/chk_000002 output.dir=out_3i_rB > /dev/null
    echo " restart (ionization, laser losses, trapped beam with beam loading), serial:"; python3 restart_check.py out_3i_rA out_3i_rB 0 || true
    if [ -n "$MPIRUN" ]; then
        rm -rf out_3i_rA/checkpoints
        OMP_NUM_THREADS=1 $MPIRUN 3 $QS $M output.dir=out_3i_rP > /dev/null 2>&1
        echo " the same, 3 MPI ranks vs serial:"; python3 cmp_runs.py out_3i_rA out_3i_rP 1e-10 || true
    fi
    rm -rf out_3i_*
}

sec40() {
    echo "== 40. laser: second derivative of the envelope (laser.second_derivative) =="
    D="laser_dispersion.in time.steps=$(q 100 50)"
    $QS $D output.dir=out_disp_off > /dev/null
    echo " dispersion in a uniform plasma, second derivative dropped (default):"; python3 laser_dispersion_check.py out_disp_off 3 1
    $QS $D laser.second_derivative=on output.dir=out_disp_on > /dev/null
    echo " the same with laser.second_derivative = on:"; python3 laser_dispersion_check.py out_disp_on 3 2
    if [ -n "$MPIRUN" ]; then
        OMP_NUM_THREADS=1 $MPIRUN 3 $QS $D laser.second_derivative=on output.dir=out_disp_p > /dev/null 2>&1
        echo " the same, 3 MPI ranks vs serial (fields to round-off):"; python3 -c "
import sys, glob, os; sys.path.insert(0, '../tools')
from quarz_read import read_fields
f = sorted(glob.glob('out_disp_on/fields_*.bin'))[-1]; a, b = read_fields(f), read_fields('out_disp_p/' + os.path.basename(f))
print('  envelope at the last step:', 'OK' if all(abs(a[k] - b[k]).max() < 1e-12 * abs(a['a_re']).max() for k in ('a_re', 'a_im')) else 'FAIL')"
    fi
    rm -rf out_disp_*
}

sec41() {
    echo "== 41. optimal beam loading: the witness built slice by slice (<beam>.optimal_loading) =="
    local D="optload.in xi.step=$(q 0.02 0.04) driver.nparticles=$(q 400000 100000) witness.nparticles=$(q 200000 50000)"
    local F="witness.profile=file witness.optimal_loading=0"
    $QS $D output.dir=out_ol_a | grep "optimal loading" | sed 's/, largest deviation[^,]*,/,/'
    echo " smooth driver, charge of the slices vs an independent quasi-static program:"
    $QS $D driver.analytic=1 output.dir=out_ol_r > /dev/null; python3 optload_check.py ref out_ol_r
    echo " a new run with the particles written by the first one (weights fixed, no loading):"
    $QS $D $F witness.file=out_ol_a/beam_witness_000000.bin output.dir=out_ol_b > /dev/null; python3 optload_check.py flat out_ol_b out_ol_a
    echo " for comparison the bunch of the deck with the same charge, constant along xi:"
    $QS $D witness.optimal_loading=0 witness.n0=$(python3 optload_check.py n0 out_ol_a 10) output.dir=out_ol_c > /dev/null; python3 optload_check.py flat out_ol_c out_ol_a
    echo " linear shape of the beam particles in xi, and the new run with its particles:"
    $QS $D beams.xi_shape=linear output.dir=out_ol_l > /dev/null
    $QS $D $F beams.xi_shape=linear witness.file=out_ol_l/beam_witness_000000.bin output.dir=out_ol_m > /dev/null; python3 optload_check.py flat out_ol_m out_ol_l
    echo " wanted field 10 % stronger per unit length towards the tail (optimal_loading_target):"
    $QS $D "witness.optimal_loading_target(xi,xi0,Ez0)=Ez0*(1+0.1*(xi0-xi))" output.dir=out_ol_t > /dev/null; python3 optload_check.py target out_ol_t 0.1
    if [ -n "$MPIRUN" ]; then
        OMP_NUM_THREADS=1 $QS $D output.dir=out_ol_s > /dev/null; OMP_NUM_THREADS=1 $MPIRUN 3 $QS $D output.dir=out_ol_p > /dev/null 2>&1
        echo " 3 MPI ranks vs serial:"; python3 optload_check.py same out_ol_s out_ol_p
    fi
    rm -rf out_ol_*
}

sec42() {
    echo "== 42. sub-steps of slow beam particles (<beam>.substeps_per_betatron) =="
    echo " cold beam of gamma = 50 in an ion channel, global step 50 = 0.8 betatron periods, sub-steps per period 0 (off), 20, 40:"
    local N p=""
    for N in 0 20 40; do $QS betatron.in witness.gamma=50 time.steps=20 time.dt=50 witness.substeps_per_betatron=$N output.dir=out_ss_b > /dev/null; python3 diag_check.py orbit out_ss_b 50; done
    echo " driver of gamma = 60 that loses energy to its wake over 200 c/omega_p; reference: global step 0.25 without sub-steps:"
    ss() { local n=$1 d=$2 s=$3; shift 3; $QS substeps.in time.dt=$d time.steps=$s output.beam_every=$s driver.nparticles=$(q 100000 40000) output.dir=out_ss_$n "$@" > /dev/null; }
    ss ref $(q 0.25 0.5) $(q 800 400) driver.substeps_per_betatron=0
    for p in "20 10" "10 20"; do
        ss a $p driver.substeps_per_betatron=0; python3 diag_check.py spectrum "step ${p% *}, no sub-steps" out_ss_a out_ss_ref
        ss b $p; python3 diag_check.py spectrum "step ${p% *}, 20 per period" out_ss_b out_ss_ref
    done
    rm -rf out_ss_*
}

sec43() {
    echo "== 43. energy balance along the box (output.energy, output.extrema) =="
    local R; en() { local n=$1; shift; $QS energy.in output.dir=out_en_$n "$@" > /dev/null; }
    en a xi.step=0.04; python3 diag_check.py energy "driver and witness, blowout" out_en_a/energy_000000.txt
    en b "grid.regions=0.5:0.005 3.5:0.01 10:0.03" xi.step=$(q 0.01 0.02); python3 diag_check.py energy "finer cells and steps" out_en_b/energy_000000.txt
    python3 diag_check.py extrema out_en_a
    en m xi.step=0.04 grid.m_max=1 driver.x0=0.1; python3 diag_check.py energy "driver off the axis (m = 1)" out_en_m/energy_000000.txt
    en p grid.geometry=planar beams=driver driver.n0=0.5; python3 diag_check.py energy "planar geometry" out_en_p/energy_000000.txt
    $QS laser_linear.in laser.a0=1 time.steps=0 output.energy=1 output.every=1 output.dir=out_en_l > /dev/null; python3 diag_check.py energy "laser pulse, a0 = 1" out_en_l/energy_000000.txt
    if [ -n "$MPIRUN" ]; then
        local P="energy.in xi.step=0.04 witness.analytic=0 witness.nparticles=20000 beams.xi_shape=ngp electrons.trajectories=20"
        OMP_NUM_THREADS=1 $QS $P output.dir=out_en_s > /dev/null; OMP_NUM_THREADS=1 $MPIRUN 3 $QS $P output.dir=out_en_q > /dev/null 2>&1
        echo " 3 MPI ranks vs serial:"; for R in energy_000000.txt extrema.txt traj_electrons_000000.txt; do python3 diag_check.py same out_en_s/$R out_en_q/$R 1e-9; done
    fi
    rm -rf out_en_*
}

sec44() {
    echo "== 44. beams from Twiss parameters or with a focus (<beam>.twiss_alpha, .twiss_beta, .z_focus) =="
    $QS twiss.in focus.nparticles=$(q 400000 100000) twiss.nparticles=$(q 400000 100000) waist.nparticles=$(q 400000 100000) > out_tw.log
    grep "at the start" out_tw.log; python3 diag_check.py twiss out_tw; rm -rf out_tw out_tw.log
}

sec45() {
    echo "== 45. plasma trajectories and lost beam particles (<species>.trajectories, <beam>.lost_particles) =="
    local h
    for h in 0.04 0.02; do $QS energy.in xi.min=-8 xi.step=$h electrons.trajectories=20 output.dir=out_tj > /dev/null; echo " step $h:"; python3 diag_check.py traj out_tj; done
    local S="substeps.in driver.nparticles=40000 driver.lost_particles=1 beams.xi_shape=ngp"
    $QS $S output.dir=out_ls > /dev/null; python3 diag_check.py lost out_ls driver
    if [ -n "$MPIRUN" ]; then OMP_NUM_THREADS=1 $MPIRUN 3 $QS $S output.dir=out_lp > /dev/null 2>&1; echo " 3 MPI ranks:"; python3 diag_check.py lost out_lp driver; fi
    echo " restart in the middle of the run with sub-steps (expected: bit-identical):"
    OMP_NUM_THREADS=1 $QS $S checkpoint.every=10 checkpoint.at_end=0 output.dir=out_ra > /dev/null
    cp -r out_ra out_rb; OMP_NUM_THREADS=1 $QS $S restart.from=out_ra/checkpoints/$(ls out_ra/checkpoints | head -n 1) output.dir=out_rb > /dev/null
    for h in beams.txt lost_driver.txt; do cmp -s out_ra/$h out_rb/$h && echo "  $h OK" || echo "  $h FAIL"; done
    rm -rf out_tj out_ls out_lp out_ra out_rb
}

MODE=$(q full quick); TMP=$(mktemp -d); T0=$(date +%s)
run_section() {   # runs one section in its own subshell (environment changes stay local)
    local n=$1 t=$(date +%s)
    # results = stdout; stderr (Kokkos/MPI warnings, error messages) is kept apart and shown on failure
    ( set -e; "sec$n" ) > "$TMP/$n.out" 2> "$TMP/$n.err"
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo " SECTION $n ABORTED (exit code $rc); last messages:" >> "$TMP/$n.out"
        tail -5 "$TMP/$n.err" | sed 's/^/   | /' >> "$TMP/$n.out"
    fi
    echo $(( $(date +%s) - t )) > "$TMP/$n.time"
}
running=0
for n in $SECTIONS; do
    run_section "$n" &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
done
wait
for n in $SECTIONS; do grep -v "^$" "$TMP/$n.out"; done > "$TMP/all.txt"
cat "$TMP/all.txt"
echo "-- timing ($MODE mode, $JOBS parallel, $OMP_NUM_THREADS threads each): $(for n in $SECTIONS; do printf "%s:%ss " $n $(cat $TMP/$n.time); done)total $(( $(date +%s) - T0 )) s" >&2
REF=reference_$MODE.txt; RC=0
if [ "$CMP" = 1 ]; then python3 compare_results.py "$REF" "$TMP/all.txt" $SECTIONS || RC=1; fi
if [ "$UPD" = 1 ]; then python3 compare_results.py --update "$REF" "$TMP/all.txt" $SECTIONS; fi
rm -rf "$TMP"
exit $RC
