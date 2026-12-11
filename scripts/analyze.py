import csv, sys, statistics as st
from collections import defaultdict
rows=[r for r in csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'results.csv')) if r['gflops']]
bad=[r for r in rows if r['ok']!='1']
D=defaultdict(dict)
for r in rows:
    if r['ok']!='1': continue
    D[(int(r['nproc']),r['kernel'],r['uplo'])].setdefault(r['build'],[]).append(r)
print("bad runs:",len(bad))
print(f"{'np':>2} {'kernel':7}{'u'} {'base GF/s med [min-max]':>27} {'pr GF/s med [min-max]':>27} {'pr/base':>8} {'paired ratio range':>18} {'RSS/rank MB b->p':>18} {'busy':>5}")
for key in sorted(D):
    b=D[key].get('base',[]); p=D[key].get('pr',[])
    if not b or not p: continue
    gb=[float(x['gflops']) for x in b]; gp=[float(x['gflops']) for x in p]
    pb={x['rep']:float(x['gflops']) for x in b}; pp={x['rep']:float(x['gflops']) for x in p}
    pr=[pp[k]/pb[k] for k in pb if k in pp]
    rb=st.median(int(x['maxrss_max_kb']) for x in b)/1024; rp=st.median(int(x['maxrss_max_kb']) for x in p)/1024
    busy=max(max(float(x['busy_before']),float(x['busy_after'])) for x in b+p)
    print(f"{key[0]:>2} {key[1]:7}{key[2]} {st.median(gb):9.1f} [{min(gb):6.0f}-{max(gb):6.0f}] n={len(gb)} {st.median(gp):9.1f} [{min(gp):6.0f}-{max(gp):6.0f}] n={len(gp)} {st.median(gp)/st.median(gb):8.3f} {min(pr):8.3f}-{max(pr):5.3f} {rb:8.0f}->{rp:6.0f} {busy:5.2f}")
