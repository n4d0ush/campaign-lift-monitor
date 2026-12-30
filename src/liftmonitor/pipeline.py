"""Voegt de stappen samen en schrijft data/ en reports/."""
import json

from . import anomaly, lift, plots
from .config import CFG, DATA, REPORTS
from .simulate import simulate
from .warehouse import build_daily, to_wide


def analyse(cfg, only_clean=False):
    """Alles in het geheugen; handig voor tests en gevoeligheidsanalyse."""
    raw, camp, errors, truth = simulate(cfg)
    daily = build_daily(raw)
    wide = to_wide(daily)
    clean_truth = truth.pivot(index="date", columns="market", values="true_bookings")

    sc = anomaly.scores(wide, cfg)
    thr = {k: anomaly.threshold(s, cfg) for k, s in sc.items()}
    anom = {k: anomaly.evaluate(s, thr[k], errors, cfg) for k, s in sc.items()}

    # Drie versies van dezelfde meting: ruw, verdachte dagen eruit, en zonder meetfouten
    versions = {"ruwe_data": wide, "verdachte_dagen_eruit": wide.mask(sc["robuust"] >= thr["robuust"]),
                "zonder_meetfouten": clean_truth}
    if only_clean:
        versions = {"verdachte_dagen_eruit": versions["verdachte_dagen_eruit"]}
    est, res = {}, {}
    for name, w in versions.items():
        est[name] = lift.measure(w, camp, lift.placebo_errors(w, cfg), cfg)
        res[name] = lift.score(est[name], camp, cfg)
    return dict(raw=raw, campaigns=camp, errors=errors, truth=truth, daily=daily, versions=versions,
                scores=sc, thresholds=thr, est=est,
                metrics=dict(campagnes=res, meetfouten=anom))


def run(cfg=CFG):
    a = analyse(cfg)
    DATA.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    a["raw"].to_csv(DATA / "raw_bookings.csv", index=False)
    for k in ("campaigns", "errors", "daily"):
        a[k].to_csv(DATA / f"{k}.csv", index=False)
    a["versions"]["verdachte_dagen_eruit"].to_csv(DATA / "wide_clean.csv")
    a["scores"]["robuust"].div(a["thresholds"]["robuust"]).to_csv(DATA / "suspicion.csv")
    a["est"]["verdachte_dagen_eruit"].to_csv(DATA / "estimates.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(a["metrics"], indent=2), encoding="utf-8")
    c = a["campaigns"]
    cid = c.assign(l=c.true_extra / c.true_base)[c.true_base > c.true_base.median()].sort_values("l").campaign_id.iloc[-1]
    plots._save(plots.example(a["versions"]["verdachte_dagen_eruit"], c, cid, cfg), "3_voorbeeld_campagne.png")
    return a["metrics"]
