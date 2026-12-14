# Test-only instrumentation: delay the helper threads (thidx > 0) of the tile panel kernel right
# before the work they do after the last rendezvous (scaling their tiles of the last column of L).
# The delay is read from GETRF_HELPER_DELAY_US (0 or unset = no delay). Never committed.
import sys
p = sys.argv[1] + '/src/cores/core_zgetrf_rectil.c'
s = open(p).read()
anchor = ("                else\n                {\n                    if ( cabs(pivval) >= sfmin ) {\n"
          "                        pivval = 1.0 / pivval;\n\n                        for( it = ft; it < lt; it++)")
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, anchor.replace("                {\n", "                {\n                    getrf_test_delay();\n", 1))
inc = '#include "common.h"\n'
assert s.count(inc) == 1
s = s.replace(inc, inc + '#include <stdlib.h>\n#include <unistd.h>\nstatic void getrf_test_delay(void) {\n'
              '    static int us = -1;\n    if (us < 0) { const char *e = getenv("GETRF_HELPER_DELAY_US"); us = e ? atoi(e) : 0; }\n'
              '    if (us > 0) usleep(us);\n}\n')
open(p, 'w').write(s)
print("delay added to", p)
