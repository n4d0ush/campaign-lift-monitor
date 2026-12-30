"""Klein dashboard. Start met: streamlit run dashboard.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st

from liftmonitor import plots
from liftmonitor.config import CFG, DATA
from liftmonitor.lift import METHODS

st.set_page_config(page_title="Campagne-effect", layout="wide")
st.title("Leverde deze campagne echt iets op?")
st.caption("Alle data is gesimuleerd. Dit zijn geen cijfers van KLM of Air France.")

if not (DATA / "estimates.csv").exists():
    st.warning("Draai eerst: python run_pipeline.py")
    st.stop()


@st.cache_data
def load():
    camp = pd.read_csv(DATA / "campaigns.csv", parse_dates=["start", "end"])
    est = pd.read_csv(DATA / "estimates.csv")
    wide = pd.read_csv(DATA / "wide_clean.csv", index_col=0, parse_dates=True)
    raw = pd.read_csv(DATA / "daily.csv", parse_dates=["date"])
    susp = pd.read_csv(DATA / "suspicion.csv", index_col=0, parse_dates=True)
    return camp, est, wide, raw, susp


camp, est, wide, raw, susp = load()
tab1, tab2 = st.tabs(["Campagnes", "Meetfouten"])


def pct(x):
    return f"{100 * x:+.1f}%".replace(".", ",")


def euro(x):
    return f"€ {x:,.0f}".replace(",", ".")


with tab1:
    a, b = st.columns(2)
    cid = a.selectbox("Campagne", camp.campaign_id)
    method = b.selectbox("Methode", list(METHODS), index=len(METHODS) - 1, format_func=METHODS.get)
    c = camp.set_index("campaign_id").loc[cid]
    e = est[(est.campaign_id == cid) & (est.method == method)].iloc[0]
    k = st.columns(4)
    k[0].metric("Gemeten effect", pct(e.lift))
    k[1].metric("Marge van gemeten extra boekingen", euro(e.extra * CFG.margin_per_booking))
    k[2].metric("Kosten", euro(c.cost))
    k[3].metric("Echt effect (alleen bekend in simulatie)", pct(c.true_extra / c.true_base))
    st.write(f"Het effect ligt volgens de foutmarge tussen {pct(e.lo)} en {pct(e.hi)}.")
    if e.lo <= 0 <= e.hi:
        st.info("Nul ligt binnen de foutmarge: met deze meting alleen kun je niet zeggen dat de campagne werkte.")
    st.pyplot(plots.example(wide, camp, cid, CFG, method))

with tab2:
    st.write("Een waarde boven 1 is een melding: de dag wijkt sterker af dan de drempel.")
    m = st.selectbox("Markt", wide.columns)
    st.line_chart(raw[raw.market == m].set_index("date").bookings.loc[CFG.eval_start:], y_label="Boekingen per dag")
    recent = susp.loc[CFG.eval_start:, m]
    st.dataframe(recent[recent >= 1].sort_values(ascending=False).rename("Mate van afwijking").round(2))
