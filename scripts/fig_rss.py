import glob, numpy as np
from common import *
import os; TR = os.environ.get("TRACE_DIR", "traces")
kerns = [("dsyrk", "SYRK  N=K=20000"), ("dsyr2k", "SYR2K  N=K=16000"), ("dsymm", "SYMM  M=N=16000")]
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
for ax, (k, lab) in zip(axes, kerns):
    for b, name, c in [("base", "master", BASE), ("pr", "this PR", PR)]:
        for i, f in enumerate(sorted(glob.glob(f"{TR}/{k}-{b}-*.rss"))):
            d = np.loadtxt(f)
            ax.plot(d[:, 0], d[:, 1] / 2**20, color=c, lw=1.0, label=name if i == 0 else None)
    ax.set_title(lab, loc="left"); ax.set_xlabel("time since launch (s)")
axes[0].set_ylabel("RSS per rank (GB)"); axes[0].legend(loc="upper left")
fig.tight_layout(); save(fig, "fig_rss")
