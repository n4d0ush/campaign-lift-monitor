"""Alle aannames op een plek. Niets hiervan komt van KLM; het zijn eigen keuzes."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SQL = ROOT / "sql"


@dataclass(frozen=True)
class Config:
    seed: int = 7
    n_markets: int = 24

    # Tijd. Kalibreren gebeurt alleen voor eval_start, beoordelen alleen erna.
    start: str = "2022-11-01"
    calib_start: str = "2024-07-01"
    eval_start: str = "2025-07-01"
    end: str = "2026-06-30"

    # Boekingen per markt per dag (kleinste en grootste markt)
    min_bookings: float = 40
    max_bookings: float = 1500

    # Hoe onrustig de markt is. 1.0 = standaard, 1.5 = alle schokken 50% groter.
    turbulence: float = 1.0

    # Campagnes: 28 dagen, twee per markt in het beoordelingsjaar
    campaign_days: int = 28
    campaigns_per_market: int = 2
    share_zero_effect: float = 0.25   # deel van de campagnes dat niets doet
    min_lift: float = 0.03            # echte extra boekingen: 3% tot 15%
    max_lift: float = 0.15
    season_bias: float = 1.0          # 0 = startdatum geloot, hoger = vaker in een stijgend seizoen

    # Wat het advertentieplatform claimt: deel van het echte effect plus
    # boekingen die er zonder advertentie ook waren geweest.
    platform_captures: float = 0.8
    platform_overclaim: tuple = (0.04, 0.12)

    # Geld
    margin_per_booking: float = 60.0
    cost_share: tuple = (0.02, 0.08)  # kosten als deel van normale boekingsmarge

    # Meetfouten
    error_rate: float = 1 / 45        # kans per markt per dag dat er een fout start
    error_max_days: int = 4
    sale_rate: float = 1 / 40         # echte tariefacties per regio (geen fout!)

    # Meten
    train_days: int = 180
    season_window: int = 29           # dagen; gladstrijken van vorig jaar
    ridge_alpha: float = 0.3          # gekozen op het kalibratiejaar (zie tune_ridge.py)
    interval: float = 0.90

    # Meldingen
    alerts_per_week: int = 5


CFG = Config()
CHANNELS = ("search", "email", "display", "direct")
