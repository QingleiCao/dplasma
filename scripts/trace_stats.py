import pbt2ptt, glob, numpy as np, pandas as pd, sys, json, os, warnings
warnings.filterwarnings("ignore")
TR = os.environ.get("TRACE_DIR", "traces")
def load(tag):
    cache = f"{TR}/{tag}.pkl"
    if os.path.exists(cache): return pd.read_pickle(cache)
    t = pbt2ptt.read(sorted(glob.glob(f"{TR}/{tag}-*.prof")))
    inv = {v: k for k, v in t.event_types.items()}
    e = t.events.copy(); e["name"] = e.type.map(inv)
    keep = e.name.str.contains("::") | e.name.str.startswith("RDEP_DATA_PLD") | (e.name == "RDEP_ACTIVATE") | e.name.str.startswith("PARSEC RUNTIME")
    e = e[keep][[c for c in ["node_id","stream_id","name","begin","end","m","n","k","msg_size","src","dst"] if c in e.columns]]
    e.to_pickle(cache); return e
def stats(tag, nthreads=int(os.environ.get("NTHREADS", 9))):
    e = load(tag); out = {}
    task = e[e.name.str.contains("::") & ~e.name.str.startswith("PARSEC RUNTIME")]
    comp = task[~task.name.str.contains("in_data|read_")]
    rcv = e[e.name == "RDEP_DATA_PLD_RCV"]
    per = []
    for r, g in comp.groupby("node_id"):
        t0, t1 = g.begin.min(), g.end.max()
        span = (t1 - t0); busy = (g.end - g.begin).sum() / (nthreads * span)
        rr = rcv[rcv.node_id == r]
        # max in-flight receive bytes
        ev = pd.concat([pd.DataFrame({"t": rr.begin, "d": rr.msg_size}), pd.DataFrame({"t": rr.end, "d": -rr.msg_size})]).sort_values("t")
        inflight = ev.d.cumsum().max() if len(ev) else 0
        per.append(dict(rank=r, span=span/1e9, busy=busy, nrcv=len(rr), rcv_mb=rr.msg_size.sum()/2**20,
                        rcv_lat_ms=((rr.end-rr.begin).median()/1e6) if len(rr) else 0, inflight_mb=inflight/2**20))
    per = pd.DataFrame(per)
    gemm = comp[comp.name.str.contains("gemm|SYMM|HEMM", case=False)]
    work = (comp.end - comp.begin).sum() / 1e9
    return dict(tag=tag, span_s=per.span.max(), span_min=per.span.min(), work_s=work,
                util=work / (len(per) * nthreads * per.span.max()), busy=per.busy.mean(),
                gemm_ms=(gemm.end-gemm.begin).median()/1e6, ngemm=len(gemm),
                nrcv=int(per.nrcv.sum()), rcv_gb=per.rcv_mb.sum()/1024,
                rcv_lat_ms=float(rcv.pipe(lambda r: (r.end-r.begin).median()/1e6)) if len(rcv) else 0,
                inflight_mb=per.inflight_mb.max(), nact=int((e.name == "RDEP_ACTIVATE").sum()))
if __name__ == "__main__":
    rows = [stats(t) for t in sys.argv[1:]]
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.3f}"))
