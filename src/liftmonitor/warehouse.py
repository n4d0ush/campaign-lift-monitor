"""Draait de SQL-bestanden lokaal met DuckDB (een database in een enkel proces)."""
import duckdb
import pandas as pd

from .config import SQL


def build_daily(raw: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("raw_bookings", raw)
    con.execute("CREATE TABLE daily_bookings AS " + (SQL / "01_daily_bookings.sql").read_text(encoding="utf-8"))
    out = con.execute((SQL / "02_same_weekday.sql").read_text(encoding="utf-8")).df()
    con.close()
    out["date"] = pd.to_datetime(out["date"])
    return out


def to_wide(daily: pd.DataFrame, col: str = "bookings") -> pd.DataFrame:
    """Rijen = dagen, kolommen = markten."""
    return daily.pivot(index="date", columns="market", values=col).astype(float)
