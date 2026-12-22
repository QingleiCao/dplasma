#!/bin/bash
# build6.sh [preview dir] [dpi]: revision 6. Numbers, table, figure and CSV files from the logs of the evaluated commit (scripts/r6.py); the tables of
# earlier commits (gen/, written by build.sh from the logs of revisions 1 to 5) are used as they are. Then report.pdf with Tectonic; the CSV files are embedded by xdvipdfmx.
cd "$(dirname "$0")"; D=${R6:-/home/qcao3/review-pr191.Ug8qSY/r6}
[ -d "$D" ] && { ~/miniconda3/bin/python3 scripts/r6.py $D . fig > gen/r6.out 2>&1 || { tail -5 gen/r6.out; exit 1; }; }
cp gen/r6_runs.csv pr191-performance.csv; cp gen/r6_checks.csv pr191-checks.csv
export LD_LIBRARY_PATH=$(ls -d ~/miniconda3/pkgs/*/lib | tr '\n' ':')$LD_LIBRARY_PATH
TEC=$(ls ~/miniconda3/pkgs/tectonic-0.17.0-*/bin/tectonic | head -1); $TEC -X compile --keep-logs report.tex > build.out 2>&1 || { grep -E "^!|error" build.out | head; exit 1; }
grep -E "Overfull|undefined|multiply" build.out | sort | uniq -c
PD=$(ls -d ~/miniconda3/pkgs/poppler-*/bin | head -1); $PD/pdfinfo report.pdf 2>/dev/null | grep Pages; $PD/pdfdetach -list report.pdf 2>/dev/null
[ -n "$1" ] && { mkdir -p $1; rm -f $1/rp-*.png; $PD/pdftoppm -r ${2:-60} -png report.pdf $1/rp 2>/dev/null; }
true
