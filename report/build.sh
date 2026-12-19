#!/bin/bash
# Build report.pdf with Tectonic (from the miniconda package cache)
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$(ls -d ~/miniconda3/pkgs/*/lib | tr '\n' ':')$LD_LIBRARY_PATH
python3 scripts/make_report.py > gen/make_report.out 2>&1 || { tail -5 gen/make_report.out; exit 1; }
~/miniconda3/pkgs/tectonic-0.17.0-*/bin/tectonic -X compile --keep-logs report.tex > build.out 2>&1; rc=$?
grep -E "^error|Undefined|undefined|Overfull" build.out report.log | grep -v "no version information" | head -20
echo "tectonic rc=$rc"; ~/miniconda3/pkgs/poppler-26*/bin/pdfinfo report.pdf 2>/dev/null | grep -E "Pages|File size"
