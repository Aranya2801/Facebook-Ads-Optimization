import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# keep the same colour per policy in every figure
COLORS = {
    "Uniform": "#9e9e9e",
    "eps-greedy (0.1)": "#e7a33e",
    "eps-greedy (decay)": "#c46a1b",
    "UCB1": "#7fa7d6",
    "UCB-Tuned": "#2f6db3",
    "KL-UCB": "#173f73",
    "Thompson": "#2a9d55",
    "A/B test (ETC)": "#c0392b",
    "Discounted TS": "#7b4fa3",
    "Discounted UCB": "#b48ad6",
    "LinUCB": "#d35400",
}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "legend.frameon": False,
})

# quick mode for CI / smoke tests:  QUICK=1 python experiments/...
import os
QUICK = os.environ.get("QUICK") == "1"


def n_runs(full):
    return 8 if QUICK else full


def horizon(full):
    return min(full, 2000) if QUICK else full


def plot_regret(ax, res, label=None, every=1):
    reg = res["regret"]
    x = res.get("steps", np.arange(1, reg.shape[1] + 1))[::every]
    mean = reg.mean(axis=0)[::every]
    lo, hi = np.percentile(reg, [10, 90], axis=0)
    c = COLORS.get(res["name"], None)
    ax.plot(x, mean, label=label or res["name"], color=c, lw=1.6)
    ax.fill_between(x, lo[::every], hi[::every], color=c, alpha=0.12, lw=0)


def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    print("  saved figures/" + name)
