"""Herhaalt de proef in 10 gesimuleerde werelden, zodat een conclusie niet aan
een toevallige dataset hangt. Duurt ongeveer 5 tot 10 minuten.

Drie situaties:
- standaard:  campagnes starten vaak als het seizoen al stijgt
- geloot:     zelfde campagnes, maar de startdatum is geloot
- onrustig:   als standaard, met 50% grotere schokken in de markt
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # processen niet laten vechten om de processor
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd

from liftmonitor import plots
from liftmonitor.config import CFG, REPORTS
from liftmonitor.pipeline import analyse

SITUATIONS = {"standaard": {}, "geloot": {"season_bias": 0.0}, "onrustig": {"turbulence": 1.5}}


def one(job):
    seed, name = job
    m = analyse(replace(CFG, seed=seed, **SITUATIONS[name]), only_clean=name != "standaard")["metrics"]
    lift = [dict(situatie=name, seed=seed, data=v, methode=k, **r)
            for v, d in m["campagnes"].items() for k, r in d.items()]
    anom = [dict(situatie=name, seed=seed, methode=k, **r) for k, r in m["meetfouten"].items()]
    return lift, anom


if __name__ == "__main__":
    jobs = [(s, n) for n in SITUATIONS for s in range(101, 111)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, jobs))
    lift = pd.DataFrame([r for a, _ in res for r in a])
    anom = pd.DataFrame([r for _, b in res for r in b])
    lift.to_csv(REPORTS / "robustness_campagnes.csv", index=False)
    anom.to_csv(REPORTS / "robustness_meetfouten.csv", index=False)
    a = lift.drop(columns="seed").groupby(["situatie", "data", "methode"]).mean().round(3)
    b = anom.drop(columns="seed").groupby(["situatie", "methode"]).mean().round(3)
    (REPORTS / "robustness.json").write_text(json.dumps(dict(
        campagnes=json.loads(a.reset_index().to_json(orient="records")),
        meetfouten=json.loads(b.reset_index().to_json(orient="records"))), indent=2), encoding="utf-8")
    plots.lift_error(a.loc[("standaard", "verdachte_dagen_eruit")].to_dict("index"))
    plots.anomalies(b.loc["standaard"].to_dict("index"))
    print(a.to_string())
    print(b.to_string())
