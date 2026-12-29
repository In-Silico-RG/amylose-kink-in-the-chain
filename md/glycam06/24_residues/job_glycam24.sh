#!/bin/bash
#SBATCH -J amy_gly24
#SBATCH -p gpu_titan
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -o slurm-%j.out
# GLYCAM06j-1/TIP3P, 24 residues. Built by build_sc24.py: tleap sequence ROH 4GA x23 0GA, every linkage at
# phi 92, psi -142, 12 A buffer, 163 818 atoms. Same mdp files as the 6- and 12-residue systems:
# EM -> NVT 100 ps (gen-seed 2001) -> NPT 1 ns -> 100 ns production, xtc = sugar only. One run on one GPU
# (GROMACS 2024.4, CUDA). Can be resubmitted as it is: finished stages are skipped and production continues from md.cpt.
module load gromacs/titan
GMX=$(command -v gmx_mpi || command -v gmx); T=$SLURM_CPUS_PER_TASK
[ -f em.gro ] || { $GMX grompp -f em.mdp -c sc24.gro -p sc24.top -n idx.ndx -o em.tpr -maxwarn 2 > em_gpp.log 2>&1 && $GMX mdrun -deffnm em -ntomp $T > em.out 2>&1; }
mkdir -p r1; cd r1
sed "s/SEED/2001/" ../nvt.mdp > nvt.mdp
[ -f nvt.gro ] || { $GMX grompp -f nvt.mdp -c ../em.gro -p ../sc24.top -n ../idx.ndx -o nvt.tpr -maxwarn 2 > nvt_gpp.log 2>&1 && $GMX mdrun -deffnm nvt -ntomp $T -nb gpu -pme gpu -bonded cpu > nvt.out 2>&1; }
[ -f npt.gro ] || { $GMX grompp -f ../npt.mdp -c nvt.gro -t nvt.cpt -p ../sc24.top -n ../idx.ndx -o npt.tpr -maxwarn 2 > npt_gpp.log 2>&1 && $GMX mdrun -deffnm npt -ntomp $T -nb gpu -pme gpu -bonded cpu > npt.out 2>&1; }
[ -f md.tpr ] || $GMX grompp -f ../prod.mdp -c npt.gro -t npt.cpt -p ../sc24.top -n ../idx.ndx -o md.tpr -maxwarn 2 > md_gpp.log 2>&1
for try in 1 2 3; do
  [ -f md.gro ] && break
  $GMX mdrun -s md.tpr -deffnm md -ntomp $T -nb gpu -pme gpu -bonded cpu -cpi md.cpt -cpt 30 > md_try$try.out 2>&1
done
