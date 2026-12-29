#!/bin/bash
#SBATCH -J amy_md
#SBATCH -p gpu_titan
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -o slurm-%j.out
# usage (from this folder): sbatch job_long2.sh 24SC 100
# Extends the 10 ns production run input 24SC-prod.tpr (CHARMM36/TIP3P, GROMACS 2023) to 100 ns from the same start.
# Runs in the node's /tmp; the trr stream (x, v, f every 10 ps) goes to /dev/null through the link null.trr.
# Every hour the checkpoint and the growing xtc/edr/log are copied back; on a restart they are restored first,
# so the run continues instead of starting from zero.
module load gromacs/titan
SYS=$1; NS=$2; SRC=$PWD; OUT=$SRC/${SYS}_long; W=/tmp/amylose_${SYS}_$SLURM_JOB_ID; mkdir -p $W $OUT; cd $W
GMX=$(command -v gmx_mpi || command -v gmx); export GMX_MAXBACKUP=-1; ln -sf /dev/null null.trr
$GMX convert-tpr -s $SRC/${SYS}-prod.tpr -nsteps $((NS*500000)) -o long.tpr
[ -f $OUT/long.cpt ] && cp $OUT/long.cpt $OUT/long.xtc $OUT/long.edr $OUT/long.log .
save() { cp long.cpt $OUT/ 2>/dev/null; for f in long.xtc long.edr long.log; do rsync --append $f $OUT/ 2>/dev/null; done; }
( while sleep 3600; do save; done ) &
$GMX mdrun -s long.tpr -deffnm long -o null.trr -ntomp $SLURM_CPUS_PER_TASK -nb gpu -pme gpu -bonded cpu -cpi long.cpt -cpt 30
kill %1; save; cp long.gro long.tpr $OUT/ 2>/dev/null; rm -rf $W
