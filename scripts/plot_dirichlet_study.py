"""The Dirichlet study's result as one figure, drawn from the recorded output of tests/study_dirichlet_diffusion.py.

Run from the repository root: python3 scripts/plot_dirichlet_study.py   (matplotlib)
Reads tests/expected/study_dirichlet_diffusion.txt, writes docs/figures/dirichlet_study.png. No number is computed here
except the observed order between the two finest grids, printed on each line's label; the dotted reference is the
exact solution's amplitude exp(-0.1 (2 pi)^2) at t = 1.
"""
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG = ROOT / "tests/expected/study_dirichlet_diffusion.txt"
OUT = ROOT / "docs/figures/dirichlet_study.png"
NUM = r"([-+0-9.eE]+|nan|inf)"


def cells(text):
    """{cell: {"N": [...], "e": [...], "robin": [...]}} from the per-grid lines of the C0..C4 blocks."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.fullmatch(r"(C\d)", line.strip())
        if m:
            cur = out.setdefault(m.group(1), {"N": [], "e": [], "robin": []})
            continue
        m = re.match(rf"\s+N =\s+(\d+)\s+\|\|e\|\|_H = {NUM}", line)
        if cur is not None and m:
            cur["N"].append(int(m.group(1)))
            cur["e"].append(float(m.group(2)))
            r = re.search(rf"\|\|u_h - u_Robin\|\|_H = {NUM}", line)
            if r:
                cur["robin"].append(float(r.group(1)))
    return out


def order(N, e):
    return math.log(e[-2] / e[-1]) / math.log((N[-1] - 1) / (N[-2] - 1))


def main():
    data = cells(LOG.read_text())
    amp = math.exp(-0.1 * (2 * math.pi) ** 2)       # the exact solution's amplitude at t = 1
    ink, dim, grid = "#191919", "#666666", "#e7e7e7"
    # one colour per curve; every curve is also labelled directly
    series = [
        ("C2", "e", "#257de0", "o", "corrected scheme, against the fixed-end solution (Dirichlet)"),
        ("C0", "e", "#f47230", "s", "scheme as built, against the fixed-end solution"),
        ("C0", "robin", "#00b894", "D", "scheme as built, against the convective-end solution (Robin, Biot number 1)"),
    ]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=200)
    for cell, key, col, mk, name in series:
        N, e = data[cell]["N"], data[cell][key]
        ax.plot(N, e, color=col, lw=2, marker=mk, ms=5.5, mec="white", mew=1.2, label=name, zorder=3)
        p = order(N, e)
        txt = {"#257de0": f"corrected: order {p:.2f}", "#00b894": f"as built, convective ends: order {p:.2f}",
               "#f47230": "as built: stays at 0.149"}[col]
        dy = {"#257de0": -7, "#00b894": 7}.get(col, 0)          # the two order-2 lines end 3 % apart
        ax.annotate(txt, (N[-1], e[-1]), xytext=(8, dy), textcoords="offset points", va="center", color=ink,
                    fontsize=9.5)
    ax.annotate("0.149 is the distance between the fixed-end and convective-end exact solutions", (17, data["C0"]["e"][0]),
                xytext=(0, 9), textcoords="offset points", color=dim, fontsize=8.5, va="bottom")
    ax.axhline(amp, color=dim, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.annotate("size of the fixed-end solution at t = 1", (17, amp), xytext=(0, 4), textcoords="offset points",
                color=dim, fontsize=8.5, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([17, 33, 65, 129, 257, 513], ["17", "33", "65", "129", "257", "513"])
    ax.set_xlim(14, 3400)
    ax.set_ylim(1e-6, 0.4)
    ax.set_xlabel("grid points N", color=dim)
    ax.set_ylabel("error at t = 1, H-norm", color=dim)
    ax.grid(True, which="major", color=grid, lw=0.6)
    ax.minorticks_off()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=dim)
    fig.suptitle("A stable scheme converged, but to a rod with convective ends", x=0.06, ha="left",
                 fontsize=12.5, fontweight="bold", color=ink)
    ax.set_title("Heat equation uₜ = 0.1 uₓₓ on [0, 1], ends held at 0, initial temperature sin 2πx. Error at t = 1, log scales.",
                 loc="left", fontsize=9.5, color=dim, pad=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.74), frameon=False, fontsize=9, labelcolor=ink)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white", metadata={"Software": None})
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
