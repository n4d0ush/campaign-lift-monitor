"""Vind dagen waarop de meting niet klopt (tag weg, dubbel geteld).

Drie manieren om een 'verdacht'-score per markt per dag te maken. Elke score
gebruikt alleen data tot en met die dag.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SCORES = {
    "vaste_regel": "Vaste regel (vs vorige week)",
    "robuust": "Mediaan + andere markten",
    "ml": "Machine learning (boosting)",
}


def _features(wide):
    ly = np.log(wide.clip(lower=1))
    lags = [ly.shift(7 * k) for k in (1, 2, 3, 4)]
    with warnings.catch_warnings():       # de eerste weken hebben nog geen verleden
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(lags), axis=0)
    own = pd.DataFrame(med, index=ly.index, columns=ly.columns)
    dev = ly - own                              # afwijking van de eigen normale waarde
    others = pd.DataFrame({m: dev.drop(columns=m).median(axis=1) for m in dev})
    region = {m: [c for i, c in enumerate(dev) if i % 4 == j % 4 and c != m]
              for j, m in enumerate(dev)}
    reg = pd.DataFrame({m: dev[region[m]].median(axis=1) for m in dev})
    recent = dev.shift(1).rolling(7).median()   # loopt deze markt al langer hoger?
    return ly, own, dev, others, reg, recent


def scores(wide, cfg):
    ly, own, dev, others, reg, recent = _features(wide)
    ev = pd.Timestamp(cfg.eval_start)
    calib = (wide.index < ev) & (wide.index >= pd.Timestamp(cfg.calib_start))
    train = (wide.index < pd.Timestamp(cfg.calib_start)) & (wide.index >= wide.index[35])

    out = {"vaste_regel": (wide / wide.shift(7) - 1).abs()}

    def spread(resid):                          # normale ruis per markt, ongevoelig voor uitschieters
        r = resid[calib]
        return 1.4826 * (r - r.median()).abs().median()

    resid = dev - reg
    out["robuust"] = (resid / spread(resid)).abs()

    X = np.stack([f.to_numpy().ravel() for f in
                  (others, reg, recent, others.shift(1), reg.shift(1), own - own.expanding().mean())], axis=1)
    X = np.column_stack([X, np.repeat(wide.index.dayofweek, wide.shape[1])])
    y = dev.to_numpy().ravel()
    tr = np.repeat(train, wide.shape[1]) & np.isfinite(y)
    # absolute_error leert de mediaan, zodat meetfouten in de trainingsdata minder storen
    gb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.05,
                                       min_samples_leaf=40, random_state=cfg.seed)
    gb.fit(X[tr], y[tr])
    pred = pd.DataFrame(gb.predict(X).reshape(wide.shape), index=wide.index, columns=wide.columns)
    resid = dev - pred
    out["ml"] = (resid / spread(resid)).abs()
    return out


def threshold(score, cfg):
    """Drempel uit het kalibratiejaar die gemiddeld alerts_per_week meldingen geeft."""
    ev = pd.Timestamp(cfg.eval_start)
    s = score.loc[cfg.calib_start:ev - pd.Timedelta(days=1)]
    k = int(cfg.alerts_per_week * len(s) / 7)
    return float(np.sort(np.nan_to_num(s.to_numpy().ravel()))[-k])


def evaluate(score, thr, errors, cfg):
    s = score.loc[cfg.eval_start:]
    flag = s >= thr
    truth = pd.DataFrame(False, index=s.index, columns=s.columns)
    ev = errors[errors.end >= pd.Timestamp(cfg.eval_start)]
    found = 0
    for e in ev.itertuples():
        truth.loc[e.start:e.end, e.market] = True
        found += bool(flag.loc[e.start:e.end, e.market].any())
    n = int(flag.to_numpy().sum())
    return dict(fouten_gevonden=found, fouten_totaal=len(ev), meldingen=n,
                meldingen_per_week=n / (len(s) / 7),
                terechte_meldingen=float((flag & truth).to_numpy().sum() / max(n, 1)))
