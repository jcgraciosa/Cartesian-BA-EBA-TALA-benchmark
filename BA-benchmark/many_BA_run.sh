#!/bin/bash
#
# Submit sequential continuation jobs for Ex_ConvectionSLCN_Cartesian_benchmark9.py
#
# Each job picks up from the previous checkpoint (uw_idx > 0 reads from uw_idx - 1).
#
# Usage:
#   bash many_run9.sh
#   uw_res=32 uw_Vdeg=3 uw_Pdeg=2 bash many_run9.sh
#

# ============================================================
# uw.Params — match names used in the script exactly
# ============================================================

uw_res=${uw_res:-64}
uw_nsteps=${uw_nsteps:-50}
uw_Ra=${uw_Ra:-1e4}
uw_order=${uw_order:-1}
uw_Vdeg=${uw_Vdeg:-2}
uw_Pdeg=${uw_Pdeg:-1}
uw_Pcont=${uw_Pcont:-1}
uw_Tdeg=${uw_Tdeg:-3}
uw_elem_type=${uw_elem_type:-P}
uw_outdir=${uw_outdir:-/scratch/el06/jg0883}

start_idx=${start_idx:-0}     # first job index (0 = fresh start, >0 = continue)
end_idx=${end_idx:-49}        # last job index (inclusive)

# ============================================================
# SUBMIT
# ============================================================

PARAMS="uw_res=${uw_res},uw_nsteps=${uw_nsteps},uw_Ra=${uw_Ra},uw_order=${uw_order}"
PARAMS="${PARAMS},uw_Vdeg=${uw_Vdeg},uw_Pdeg=${uw_Pdeg},uw_Pcont=${uw_Pcont}"
PARAMS="${PARAMS},uw_Tdeg=${uw_Tdeg},uw_elem_type=${uw_elem_type},uw_outdir=${uw_outdir}"

# Submit first job
jobid=$(qsub -v "${PARAMS},uw_idx=${start_idx}" BA_runner.sh)
echo "Submitted job ${start_idx}: ${jobid}"

# Submit remaining jobs, each depending on the previous
for i in $(seq $((start_idx + 1)) ${end_idx}); do
    jobid=$(qsub -W depend=afterok:${jobid} -v "${PARAMS},uw_idx=${i}" BA_runner.sh)
    echo "Submitted job ${i}: ${jobid}"
done

echo ""
echo "All jobs submitted. Jobs ${start_idx} to ${end_idx} in sequence."
echo "Parameters: uw_res=${uw_res} uw_Ra=${uw_Ra} uw_Vdeg=${uw_Vdeg} uw_Pdeg=${uw_Pdeg} uw_Pcont=${uw_Pcont} uw_elem_type=${uw_elem_type} uw_order=${uw_order}"
