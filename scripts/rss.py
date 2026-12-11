import resource, subprocess, sys, os
r = subprocess.run(sys.argv[1:])
print("maxrss_kb rank=%s %d" % (os.environ.get("OMPI_COMM_WORLD_RANK", "?"),
      resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss), file=sys.stderr, flush=True)
sys.exit(r.returncode)
