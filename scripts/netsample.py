#!/usr/bin/env python3
"""netsample.py <output file>: every 20 ms, append "<time> <rx_bytes> <tx_bytes>" of the interface that carries 10.0.0.0/24.
Runs on any core of the job's cpuset (the ranks leave half of them idle), so that it does not take time from a rank's threads."""
import os, subprocess, sys, time
try: os.sched_setaffinity(0, range(os.cpu_count()))
except OSError: pass
iface = next(l.split()[1] for l in subprocess.run(["ip", "-o", "-4", "addr"], capture_output=True, text=True).stdout.splitlines() if l.split()[3].startswith("10.0.0."))
rx = open(f"/sys/class/net/{iface}/statistics/rx_bytes"); tx = open(f"/sys/class/net/{iface}/statistics/tx_bytes")
with open(sys.argv[1], "w", buffering=1) as out:
    while True:
        rx.seek(0); tx.seek(0)
        out.write(f"{time.time():.4f} {rx.read().strip()} {tx.read().strip()}\n")
        time.sleep(0.02)
