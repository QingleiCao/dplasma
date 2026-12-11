import subprocess, sys, os, time
out = sys.argv[1]; args = sys.argv[2:]
rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
p = subprocess.Popen(args); t0 = time.time(); rows = []
while p.poll() is None:
    try:
        with open(f"/proc/{p.pid}/status") as f:
            for l in f:
                if l.startswith("VmRSS:"): rows.append((time.time()-t0, int(l.split()[1]))); break
    except FileNotFoundError: break
    time.sleep(0.02)
with open(f"{out}-{rank}.rss", "w") as f:
    for t, r in rows: f.write(f"{t:.3f} {r}\n")
sys.exit(p.returncode)
