import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use(__file__.rsplit('/',1)[0] + "/paper.mplstyle")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
BASE = "0.62"; PR = "#0072B2"; ACCENT = "#D55E00"
NAMES = {"dsyrk": "SYRK", "zherk": "HERK", "dsyr2k": "SYR2K", "zher2k": "HER2K", "dsymm": "SYMM", "zhemm": "HEMM"}
def save(fig, stem):
    fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.png", dpi=170)
