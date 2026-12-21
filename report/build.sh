#!/bin/bash
# Regenerate numbers, tables and figures from the logs of the commits (make_report.py, then combine.py; fx_tex.py c191 for the third), then build report.pdf with Tectonic (miniconda packages).
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$(ls -d ~/miniconda3/pkgs/*/lib | tr '\n' ':')$LD_LIBRARY_PATH
~/miniconda3/bin/python3 scripts/make_report.py && ~/miniconda3/bin/python3 scripts/combine.py && ~/miniconda3/bin/python3 scripts/g8.py --tex > gen/g8.out 2>&1 || { tail -5 gen/g8.out; exit 1; }
# third commit (the DTD tester): numbers and table rows from the logs of build-fix (job f6.sh)
FX=/home/qcao3/dplasma/build-fix/report; timeout 300 ~/miniconda3/bin/python3 $FX/scripts/fx_tex.py c191 > gen/dtd.out 2>&1 && cp $FX/gen/c191_numbers.tex gen/dtd_numbers.tex && cp $FX/gen/c191_perf.tex gen/dtd_perf.tex && cp $FX/gen/c191_checks.tex gen/dtd_checks.tex || { tail -5 gen/dtd.out; exit 1; }
TEC=$(ls ~/miniconda3/pkgs/tectonic-0.17.0-*/bin/tectonic | head -1)
$TEC -X compile --keep-logs report.tex > build.out 2>&1 || { grep -E "^!|error" build.out | head; exit 1; }
grep -E "Overfull|undefined" build.out | sort | uniq -c
PD=$(ls -d ~/miniconda3/pkgs/poppler-*/bin | head -1); $PD/pdfinfo report.pdf 2>/dev/null | grep Pages
[ -n "$1" ] && { rm -f $1/rp-*.png; $PD/pdftoppm -r ${2:-60} -png report.pdf $1/rp 2>/dev/null; }
true
