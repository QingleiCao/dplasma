#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 64 --hint=nomultithread --mem=500G --gres=gpu:nvidia:8 -t 01:30:00 -J c191-dtd
#SBATCH -o /home/qcao3/dplasma/build-fix/logs/f6-%j.out
# The DTD tester commit on the head of ICLDisco/dplasma#191 (after #193 was combined into it).
#   M = master 6ed3519e + PaRSEC 301bae27 (build-parsec-bump/cuda-before)
#   S = cde754a7 + PaRSEC 505a6312, the head of #191 before the commit (build-jdf-shape/cuda-after)
#   F = 5dfc631e, the same with testing_zpotrf_dtd registering its matrix (build-fix/cuda-c191)
TAG=${TAG:-f6}; declare -A TD ENVV NC
source /home/qcao3/dplasma/build-fix/lib.sh
TD=([M]=$BP/cuda-before/tests [S]=$SH/cuda-after/tests [F]=$T/cuda-c191/tests); R=${REPS:-6}
declare -A ND=([1]=30000 [2]=40000 [4]=60000 [8]=80000)
for g in 8 4 2 1; do sweep stat potrf_dtd-${g}g-N${ND[$g]}-nb1000 $g $R "M S F" $(dtd $g ${ND[$g]}); done
NB=500 sweep stat potrf_dtd-8g-N60000-nb500 8 4 "S F" $(NB=500 dtd 8 60000)
echo "# part 1 done $(date -u +%FT%TZ)" >> $S
for g in 1 2 4 8; do for a in S F; do one check potrf_dtd-${g}g-N40000-check $g 1 1 $a $(dtd $g 40000 -x); done; done
one check spotrf_dtd-8g-N40000-check 8 1 1 F "@A@/testing_spotrf_dtd $C -g 8 -N 40000 -t 1000 -x $ST"
# the PTG tester is not touched by the commit: one run with -x as a sanity check of the build
one check potrf-8g-N40000-check 8 1 1 F $(potrf 8 40000 -x)
echo "# part 2 done $(date -u +%FT%TZ)" >> $S
suite S $SH/cuda-after; suite F $T/cuda-c191
echo "# end $(date -u +%FT%TZ)" >> $S
