"""Hoeveel boekingen waren er geweest ZONDER campagne?

Elke methode voorspelt dat 'zonder'-getal. Extra boekingen = gemeten - voorspeld.
Ontbrekende dagen (NaN) zijn dagen die we niet vertrouwen; die tellen niet mee
en het totaal wordt daarna teruggeschaald naar de hele campagneperiode.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

METHODS = {
    "voor_na": "Voor/na-vergelijking",
    "vorig_jaar": "Zelfde periode vorig jaar",
    "did": "Andere markten (DiD)",
    "did_seizoen": "Andere markten + seizoen",
    "ridge": "Gewogen markten + seizoen (ridge)",
}


def _controls(wide, market, start, end, campaigns):
    """Markten zonder eigen campagne in de meetperiode of de 28 dagen ervoor."""
    lo = start - (end - start) - pd.Timedelta(days=1)
    busy = campaigns[(campaigns.start <= end) & (campaigns.end >= lo)].market
    free = [c for c in wide.columns if c != market and c not in set(busy)]
    # Te weinig vrije markten? Dan toch alle andere, met de kans dat hun
    # campagnes de vergelijking vertroebelen. Beter dan niets, niet goed.
    return free if len(free) >= 3 else [c for c in wide.columns if c != market]


def _weekday_mean_total(series, target_index):
    """Vul per weekdag het gemiddelde in, zodat gaten het totaal niet scheef trekken."""
    by = series.groupby(series.index.dayofweek).mean()
    return pd.Series(by.reindex(target_index.dayofweek).to_numpy(), index=target_index).fillna(series.mean())


def season_index(wide, cfg):
    """Seizoen per markt: het gladgestreken niveau van 52 weken eerder (log).
    Voor een dag in de campagne is dat altijd data van ver voor de start."""
    smooth = np.log(wide.clip(lower=1)).rolling(cfg.season_window, center=True, min_periods=10).mean()
    return smooth.shift(364)


def counterfactual(wide, market, start, end, campaigns, method, cfg, season_all=None):
    """Voorspelde boekingen per dag zonder campagne. Gebruikt van de markt zelf
    alleen data van voor `start`."""
    days = pd.date_range(start, end)
    d = pd.Timedelta(days=len(days))
    y = wide[market]
    pre = y.loc[start - d:start - pd.Timedelta(days=1)]
    if method == "voor_na":
        return _weekday_mean_total(pre, days)
    if method == "vorig_jaar":
        lag = pd.Timedelta(days=364)      # 52 weken: dezelfde weekdag
        ly = _weekday_mean_total(y.loc[start - lag:end - lag], days)
        growth = pre.mean() / y.loc[pre.index[0] - lag:pre.index[-1] - lag].mean()
        return ly * growth
    ctr = _controls(wide, market, start, end, campaigns)
    if method == "did":
        # Hoeveel veranderde een gemiddelde andere markt? Pas dat toe op deze markt.
        change = np.log(wide.loc[days, ctr].mean() / wide.loc[pre.index, ctr].mean()).mean()
        return _weekday_mean_total(pre, days) * np.exp(change)

    # Vanaf hier: eerst het eigen seizoen van elke markt eraf, dan pas vergelijken.
    tr = pd.date_range(start - pd.Timedelta(days=cfg.train_days), days[-1])
    ix = pre.index.union(days) if method == "did_seizoen" else tr
    season = (season_index(wide, cfg) if season_all is None else season_all).loc[ix]
    adj = np.log(wide.loc[ix].clip(lower=1)) - season
    if method == "did_seizoen":
        change = (adj.loc[days, ctr].mean() - adj.loc[pre.index, ctr].mean()).mean()
        rise = season.loc[days, market].mean() - season.loc[pre.index, market].mean()
        return _weekday_mean_total(pre, days) * np.exp(change + rise)
    if method == "ridge":
        before = ix[ix < start]
        own = campaigns[(campaigns.market == market) & (campaigns.end < start)]
        keep = pd.Series(True, index=before)
        for r in own.itertuples():
            keep.loc[r.start:r.end] = False           # eigen eerdere campagnes niet meeleren
        X = adj[ctr] - adj.loc[before, ctr].median()
        rowmed = X.median(axis=1).ffill().fillna(0)
        X = X.apply(lambda c: c.fillna(rowmed))        # gat = beweegt mee met de rest

        def feats(i):
            return np.hstack([X.loc[i].to_numpy(), np.eye(7)[i.dayofweek]])

        ytr = adj.loc[before, market]
        ok = (keep & ytr.notna()).to_numpy()
        mu = ytr[ok].mean()
        model = Ridge(alpha=cfg.ridge_alpha, fit_intercept=False).fit(feats(before)[ok], ytr[ok] - mu)
        noise = np.var(ytr[ok] - mu - model.predict(feats(before)[ok]))
        # noise / 2: van het gemiddelde van de log terug naar het gemiddelde aantal
        return pd.Series(np.exp(model.predict(feats(days)) + mu + season.loc[days, market] + noise / 2),
                         index=days)
    raise ValueError(method)


def relative_lift(wide, market, start, end, campaigns, method, cfg, season_all=None):
    """(gemeten / voorspeld - 1, voorspeld totaal over de volle periode)."""
    cf = counterfactual(wide, market, start, end, campaigns, method, cfg, season_all)
    y = wide[market].loc[cf.index]
    ok = y.notna()
    return y[ok].sum() / cf[ok].sum() - 1, cf.sum()


def placebo_errors(wide, cfg, methods=tuple(METHODS)):
    """Doe alsof er campagnes waren in het kalibratiejaar, waar er geen waren.
    Wat een methode dan 'meet' is per definitie fout. Dat geeft een eerlijke
    foutmarge, met alleen data van voor het beoordelingsjaar."""
    none = pd.DataFrame(dict(market=[], start=pd.to_datetime([]), end=pd.to_datetime([])))
    d = pd.Timedelta(days=cfg.campaign_days - 1)
    stop = pd.Timestamp(cfg.eval_start) - pd.Timedelta(days=cfg.campaign_days)
    starts = pd.date_range(cfg.calib_start, stop, freq="28D")
    rows, season_all = [], season_index(wide, cfg)
    for method in methods:
        for m in wide.columns:
            for s in starts:
                r, _ = relative_lift(wide, m, s, s + d, none, method, cfg, season_all)
                rows.append((method, m, s, r))
    return pd.DataFrame(rows, columns=["method", "market", "start", "error"])


def measure(wide, campaigns, placebo, cfg):
    """Schat elke campagne met elke methode, met een interval uit de placebo's."""
    a = (1 - cfg.interval) / 2
    # Placebofout e hoort bij: gemeten/voorspeld = (1+lift)*(1+e)
    q = placebo.groupby("method").error.quantile([a, 1 - a]).unstack()
    rows, season_all = [], season_index(wide, cfg)
    for method in METHODS:
        lo_e, hi_e = q.loc[method]
        for c in campaigns.itertuples():
            r, base = relative_lift(wide, c.market, c.start, c.end, campaigns, method, cfg, season_all)
            rows.append(dict(campaign_id=c.campaign_id, method=method, lift=r, extra=r * base,
                             lo=(1 + r) / (1 + hi_e) - 1, hi=(1 + r) / (1 + lo_e) - 1))
    return pd.DataFrame(rows)


def score(est, campaigns, cfg):
    """Vergelijk met de waarheid uit de simulatie."""
    x = est.merge(campaigns, on="campaign_id")
    x["true_lift"] = x.true_extra / x.true_base
    out = {}
    for method, g in x.groupby("method"):
        zero = g[g.true_extra == 0]
        out[method] = dict(
            gemeten_bij_nul_effect_procent=100 * zero.lift.mean(),
            gemiddelde_fout_procentpunt=100 * (g.lift - g.true_lift).abs().mean(),
            scheefheid_procentpunt=100 * (g.lift - g.true_lift).mean(),
            interval_bevat_waarheid=((g.lo <= g.true_lift) & (g.true_lift <= g.hi)).mean(),
            interval_breedte_procentpunt=100 * (g.hi - g.lo).mean(),
            **_decide(g.extra, g, cfg))
    g = campaigns.assign(true_lift=campaigns.true_extra / campaigns.true_base)
    plat = g.platform_bookings / g.true_base
    out["platform"] = dict(gemeten_bij_nul_effect_procent=100 * plat[g.true_extra == 0].mean(),
                           gemiddelde_fout_procentpunt=100 * (plat - g.true_lift).abs().mean(),
                           scheefheid_procentpunt=100 * (plat - g.true_lift).mean(),
                           **_decide(g.platform_bookings, g, cfg))
    out["perfecte_kennis"] = _decide(g.true_extra, g, cfg)
    out["alles_herhalen"] = _decide(g.true_extra * 0 + np.inf, g, cfg)
    return out


def _decide(extra, g, cfg):
    """Besluit: campagne herhalen als de geschatte marge hoger is dan de kosten."""
    go = extra * cfg.margin_per_booking > g.cost
    value = g.true_extra * cfg.margin_per_booking - g.cost
    return dict(goede_besluiten=int((go == (value > 0)).sum()), aantal=int(len(g)),
                resultaat_euro=float(value[go].sum()))
