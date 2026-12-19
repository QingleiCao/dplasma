#!/bin/bash
# usage: mk.sh <build name> <src.c> <outname>
# Compile <src.c> with testing_dpotrf's flags of build b-<name> and link it the same way -> bin/<outname>
T=/home/qcao3/dplasma/build-pr178
b=$1; src=$2; out=$3
cd $T/b-$b || exit 1
c=$(ninja -t commands tests/testing_dpotrf | grep -- "-c .*testing_dpotrf.c$")
l=$(ninja -t commands tests/testing_dpotrf | tail -1); l=${l#: && }
c=$(echo "$c" | sed -E 's/ -MD -MT [^ ]+ -MF [^ ]+//; s# -o [^ ]+# -o '$T'/bin/'$out'.o#; s# -c [^ ]+# -c '$src'#')
l=$(echo "$l" | sed -E 's#tests/CMakeFiles/testing_dpotrf.dir/testing_dpotrf.c.o#'$T'/bin/'$out'.o#; s# -o tests/testing_dpotrf# -o '$T'/bin/'$out'#')
eval "$c" 2>&1 | grep -E "error" ; eval "$l" 2>&1 | grep -E "error|undefined" ; [ -x $T/bin/$out ] && echo "built $out"
