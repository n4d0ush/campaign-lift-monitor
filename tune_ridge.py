"""Hoe is ridge_alpha gekozen? Op het kalibratiejaar van een aparte wereld
(seed 99), met nep-campagnes. Het beoordelingsjaar wordt hier niet gebruikt."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from liftmonitor.config import CFG
from liftmonitor.lift import placebo_errors
from liftmonitor.simulate import simulate

if __name__ == "__main__":
    truth = simulate(replace(CFG, seed=99))[3]
    wide = truth.pivot(index="date", columns="market", values="true_bookings")
    for a in (0.1, 0.3, 1, 3, 10):
        e = placebo_errors(wide, replace(CFG, ridge_alpha=a), methods=["ridge"]).error.abs().mean()
        print(f"alpha {a:>4}: gemiddelde fout {100 * e:.2f} procentpunt")
