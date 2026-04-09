#!/bin/bash
#
# PBS job script for Ex_ConvectionSLCN_Cartesian_benchmark9.py on NCI Gadi
#
# Usage:
#   qsub conv_runner9.sh
#   qsub -v uw_idx=0,uw_res=32,uw_Vdeg=2,uw_Pdeg=1,uw_Pcont=1,uw_order=1 conv_runner9.sh
#
# All uw_* variables are passed as uw.Params CLI arguments.
# uw_idx=0 means no previous checkpoint; uw_idx>0 reads from uw_idx-1.
#

# ============================================================
# PBS DIRECTIVES
# ============================================================

#PBS -P el06
#PBS -N BA_benchmark_P2P1c
#PBS -q normalbw
#PBS -l walltime=03:00:00
#PBS -l ncpus=10
#PBS -l mem=100GB
#PBS -l jobfs=1GB
#PBS -l storage=gdata/m18+scratch/m18+scratch/el06
#PBS -l wd
#PBS -M juancarlos.graciosa@anu.edu.au
##PBS -m abe

# ============================================================
# USER CONFIGURATION
# ============================================================

INSTALL_SCRIPT=/g/data/m18/software/uw3-pixi/gadi_install_shared.sh
SCRIPT=/home/157/jg0883/BA-EBA-TALA-cartesian-benchmark/BA-benchmark-1/Ex_BA_Cartesian_benchmark.py

# Default parameter values (overridable via qsub -v)
uw_idx=${uw_idx:-0}
uw_res=${uw_res:-32}
uw_nsteps=${uw_nsteps:-200}
uw_Ra=${uw_Ra:-1e4}
uw_order=${uw_order:-1}
uw_Vdeg=${uw_Vdeg:-2}
uw_Pdeg=${uw_Pdeg:-1}
uw_Pcont=${uw_Pcont:-1}
uw_Tdeg=${uw_Tdeg:-3}
uw_elem_type=${uw_elem_type:-P}
uw_outdir=${uw_outdir:-/scratch/el06/jg0883}

# ============================================================
# ENVIRONMENT SETUP
# ============================================================

source "${INSTALL_SCRIPT}"

# ============================================================
# RUN
# ============================================================

echo "Job started:   $(date)"
echo "Job ID:        ${PBS_JOBID}"
echo "MPI ranks:     ${PBS_NCPUS}"
echo "Script:        ${SCRIPT}"
echo "Parameters:    uw_idx=${uw_idx} uw_res=${uw_res} uw_Ra=${uw_Ra} uw_nsteps=${uw_nsteps}"
echo "               uw_Vdeg=${uw_Vdeg} uw_Pdeg=${uw_Pdeg} uw_Pcont=${uw_Pcont} uw_Tdeg=${uw_Tdeg}"
echo "               uw_elem_type=${uw_elem_type} uw_order=${uw_order} uw_outdir=${uw_outdir}"
echo ""

mpiexec -x LD_PRELOAD=libmpi.so python3 "${SCRIPT}" \
    -uw_idx      ${uw_idx}      \
    -uw_res      ${uw_res}      \
    -uw_nsteps   ${uw_nsteps}   \
    -uw_Ra       ${uw_Ra}       \
    -uw_order    ${uw_order}    \
    -uw_Vdeg     ${uw_Vdeg}     \
    -uw_Pdeg     ${uw_Pdeg}     \
    -uw_Pcont    ${uw_Pcont}    \
    -uw_Tdeg     ${uw_Tdeg}     \
    -uw_elem_type ${uw_elem_type} \
    -uw_outdir   ${uw_outdir}

echo ""
echo "Job finished:  $(date)"
