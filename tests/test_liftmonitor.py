import numpy as np
import pandas as pd
import pytest

from liftmonitor import anomaly, lift
from liftmonitor.config import CFG
from liftmonitor.simulate import simulate
from liftmonitor.warehouse import build_daily, to_wide


@pytest.fixture(scope="module")
def world():
    raw, camp, errors, truth = simulate(CFG)
    daily = build_daily(raw)
    return raw, camp, errors, truth, daily, to_wide(daily)


def test_simulation_is_reproducible(world):
    pd.testing.assert_frame_equal(world[0], simulate(CFG)[0])


def test_sql_keeps_all_bookings_and_one_row_per_day(world):
    raw, _, _, _, daily, _ = world
    assert daily.bookings.sum() == raw.bookings.sum()
    assert not daily.duplicated(["market", "date"]).any()


def test_sql_compares_with_same_weekday(world):
    d = world[4]
    m = d[d.market == "M01"].reset_index(drop=True)
    assert m.bookings_week_ago[20] == m.bookings[13]


def test_campaigns_only_in_evaluation_year(world):
    assert world[1].start.min() >= pd.Timestamp(CFG.eval_start)


@pytest.mark.parametrize("method", list(lift.METHODS))
def test_counterfactual_ignores_campaign_period_of_own_market(world, method):
    """Geen leakage: de campagnedagen van de markt zelf mogen niets uitmaken."""
    camp, wide = world[1], world[5]
    c = camp.iloc[0]
    changed = wide.copy()
    changed.loc[c.start:, c.market] *= 5
    a = lift.counterfactual(wide, c.market, c.start, c.end, camp, method, CFG)
    b = lift.counterfactual(changed, c.market, c.start, c.end, camp, method, CFG)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("method", list(lift.METHODS))
def test_known_lift_is_recovered_without_noise(method):
    """In een wereld zonder ruis moet elke methode precies 10% vinden."""
    ix = pd.date_range("2024-01-01", "2026-06-30")
    wide = pd.DataFrame({f"M{i}": 100.0 * (i + 1) for i in range(6)}, index=ix)
    s = pd.Timestamp("2026-03-02")
    e = s + pd.Timedelta(days=27)
    camp = pd.DataFrame(dict(market=["M0"], start=[s], end=[e]))
    wide.loc[s:e, "M0"] *= 1.10
    r, base = lift.relative_lift(wide, "M0", s, e, camp, method, CFG)
    assert r == pytest.approx(0.10, abs=1e-6)
    assert base == pytest.approx(2800, rel=1e-6)


def test_busy_markets_are_no_controls(world):
    camp, wide = world[1], world[5]
    c = camp.iloc[0]
    overlap = camp[(camp.start <= c.end) & (camp.end >= c.start)].market
    ctr = lift._controls(wide, c.market, c.start, c.end, camp)
    assert c.market not in ctr
    if len(ctr) < CFG.n_markets - 1:
        assert not set(ctr) & set(overlap)


def test_scores_do_not_look_ahead(world):
    """Een score op dag t mag niet veranderen als de toekomst verandert."""
    wide = world[5]
    t = pd.Timestamp("2025-10-01")
    changed = wide.copy()
    changed.loc[t + pd.Timedelta(days=1):] *= 3
    a, b = anomaly.scores(wide, CFG), anomaly.scores(changed, CFG)
    for k in a:
        np.testing.assert_allclose(a[k].loc[:t], b[k].loc[:t])


def test_lost_tag_is_flagged(world):
    wide = world[5].copy()
    t = pd.Timestamp("2025-11-12")
    wide.loc[t, "M03"] *= 0.3
    s = anomaly.scores(wide, CFG)["robuust"]
    assert s.loc[t, "M03"] > anomaly.threshold(s, CFG)
