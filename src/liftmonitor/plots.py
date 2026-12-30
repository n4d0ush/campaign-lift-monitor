"""Figuren voor reports/figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .anomaly import SCORES
from .config import FIGURES
from .lift import METHODS, counterfactual

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b9b8b2", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": "#191919", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "#ffffff",
                     "axes.facecolor": "#ffffff", "axes.titlelocation": "left",
                     "axes.titleweight": "bold"})


def nl(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=140)
    plt.close(fig)


def _bars(ax, labels, vals, texts, best):
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.55, color=[BLUE if b else GREY for b in best])
    for yi, v, t in zip(y, vals, texts):
        ax.text(v, yi, "  " + t, va="center")
    ax.set_yticks(y, labels)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(0, max(vals) * 1.3)


def lift_error(res):
    names = {"platform": "Cijfer van het platform", **METHODS}
    v = [res[k]["gemiddelde_fout_procentpunt"] for k in names]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    _bars(ax, names.values(), v, [f"{nl(x)} procentpunt" for x in v], [x == min(v) for x in v])
    ax.set_title("Gemiddelde fout in het gemeten campagne-effect\n(gemiddeld over 10 gesimuleerde werelden)", fontsize=12)
    _save(fig, "1_fout_per_methode.png")


def anomalies(res):
    v = [res[k]["fouten_gevonden"] / res[k]["fouten_totaal"] * 100 for k in SCORES]
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    _bars(ax, SCORES.values(), v,
          [f"{x:.0f}% ({nl(res[k]['meldingen_per_week'])} meldingen per week)" for x, k in zip(v, SCORES)],
          [x == max(v) for x in v])
    ax.set_xlim(0, max(v) * 1.55)
    ax.set_title("Deel van de meetfouten dat gevonden wordt\n(gemiddeld over 10 gesimuleerde werelden)", fontsize=12)
    _save(fig, "2_meetfouten_gevonden.png")


def example(wide, campaigns, cid, cfg, method="ridge"):
    c = campaigns.set_index("campaign_id").loc[cid]
    cf = counterfactual(wide, c.market, c.start, c.end, campaigns, method, cfg)
    y = wide[c.market].loc[c.start - np.timedelta64(42, "D"):c.end]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.axvspan(c.start, c.end, color="#f0efec", lw=0)
    ax.plot(y.index, y, color=BLUE, lw=2, label="Gemeten boekingen")
    ax.plot(cf.index, cf, color=ORANGE, lw=2, ls="--", label="Voorspeld zonder campagne")
    ax.set_ylim(0, None)
    ax.set_ylabel("Boekingen per dag")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d-%m-%y"))
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"Campagne {cid} in markt {c.market}; grijs = campagneperiode (gesimuleerd)", fontsize=12)
    return fig
