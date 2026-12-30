"""Simuleert dagelijkse boekingen per markt en kanaal, met bekende waarheid.

Twee werelden naast elkaar:
- wat er echt gebeurde (true_bookings, base_bookings zonder campagne)
- wat het meetsysteem zag (bookings), inclusief meetfouten
"""
import numpy as np
import pandas as pd

from .config import CHANNELS, Config

MIX = np.array([0.38, 0.14, 0.10, 0.38])   # aandeel per kanaal, volgorde CHANNELS


def _ar1(rng, n, rho, sd):
    e = rng.normal(0, sd * np.sqrt(1 - rho**2), n)
    x = np.zeros(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def _campaigns(rng, cfg, dates, season):
    first = dates.get_loc(pd.Timestamp(cfg.eval_start))
    last = len(dates) - cfg.campaign_days
    half = (last - first) // cfg.campaigns_per_market
    rows = []
    for m in range(cfg.n_markets):
        for k in range(cfg.campaigns_per_market):
            starts = np.arange(first + k * half, first + (k + 1) * half - cfg.campaign_days)
            d = cfg.campaign_days
            # Marketeers plannen graag als de vraag al stijgt: dat maakt
            # een simpele voor/na-vergelijking misleidend.
            rise = np.array([season[m, s:s + d].mean() - season[m, s - d:s].mean() for s in starts])
            p = np.exp(cfg.season_bias * rise / rise.std())
            s = rng.choice(starts, p=p / p.sum())
            zero = rng.random() < cfg.share_zero_effect
            lift = 0.0 if zero else rng.uniform(cfg.min_lift, cfg.max_lift)
            rows.append((m, s, lift))
    return rows


def simulate(cfg: Config):
    """Geeft (raw, campaigns, errors, truth) terug."""
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, cfg.end)
    n, M = len(dates), cfg.n_markets
    names = [f"M{m + 1:02d}" for m in range(M)]
    region = np.arange(M) % 4
    level = np.geomspace(cfg.max_bookings, cfg.min_bookings, M)
    doy = dates.dayofyear.to_numpy() / 365.25

    q = cfg.turbulence
    world = _ar1(rng, n, 0.98, 0.06 * q)
    regional = np.array([_ar1(rng, n, 0.95, 0.04 * q) for _ in range(4)])
    season = np.zeros((M, n))
    logmu = np.zeros((M, n))
    for m in range(M):
        phase = 0.05 + 0.08 * region[m] + rng.normal(0, 0.02)
        season[m] = (rng.uniform(0.08, 0.20) * np.cos(2 * np.pi * (doy - phase))
                     + rng.uniform(0.02, 0.06) * np.cos(4 * np.pi * (doy - phase)))
        week = rng.normal(0, 0.03, 7) + np.array([.08, .06, .04, .02, -.02, -.12, -.06])
        trend = rng.normal(0.04, 0.03) * np.arange(n) / 365
        logmu[m] = (np.log(level[m]) + season[m] + week[dates.dayofweek] + trend
                    + rng.uniform(0.6, 1.4) * world + rng.uniform(0.6, 1.4) * regional[region[m]]
                    + _ar1(rng, n, 0.9, 0.03 * q) + rng.normal(0, 0.03, n))

    # Echte tariefacties: een hele regio piekt een paar dagen. Geen meetfout.
    for r in range(4):
        for t in np.flatnonzero(rng.random(n) < cfg.sale_rate):
            logmu[region == r, t:t + rng.integers(1, 4)] += rng.uniform(0.15, 0.45)

    base = rng.poisson(np.exp(logmu)).astype(float)
    true = base.copy()
    camp = []
    for m, s, lift in _campaigns(rng, cfg, dates, season):
        w = slice(s, s + cfg.campaign_days)
        extra = rng.poisson(base[m, w] * lift)
        true[m, w] += extra
        normal = base[m, w].sum()
        cost = rng.uniform(*cfg.cost_share) * normal * cfg.margin_per_booking
        claim = cfg.platform_captures * extra.sum() + rng.uniform(*cfg.platform_overclaim) * normal
        camp.append(dict(campaign_id=f"C{len(camp) + 1:02d}", market=names[m], start=dates[s],
                         end=dates[s + cfg.campaign_days - 1], cost=round(cost, 2),
                         platform_bookings=round(claim), true_extra=extra.sum(), true_base=normal))
    campaigns = pd.DataFrame(camp)

    factor = np.ones((M, n))
    errs = []
    for m in range(M):
        t = 0
        while t < n:
            if rng.random() < cfg.error_rate:
                d = int(rng.integers(1, cfg.error_max_days + 1))
                kind = rng.choice(["tag_weg", "dubbel_geteld"], p=[0.7, 0.3])
                f = rng.uniform(0.35, 0.85) if kind == "tag_weg" else rng.uniform(1.2, 1.9)
                factor[m, t:t + d] = f
                errs.append(dict(market=names[m], start=dates[t], end=dates[min(t + d, n) - 1],
                                 kind=kind, factor=round(f, 3)))
                t += d + 7
            t += 1
    errors = pd.DataFrame(errs)
    seen = np.round(true * factor)

    truth = pd.DataFrame(dict(market=np.repeat(names, n), date=np.tile(dates, M),
                              base_bookings=base.ravel(), true_bookings=true.ravel(),
                              factor=factor.ravel()))
    parts = rng.multinomial(seen.ravel().astype(int), MIX)
    raw = pd.concat([pd.DataFrame(dict(date=truth.date, market=truth.market, channel=c,
                                       bookings=parts[:, i])) for i, c in enumerate(CHANNELS)],
                    ignore_index=True)
    return raw, campaigns, errors, truth
