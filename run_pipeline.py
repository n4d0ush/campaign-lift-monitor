"""Draait alles: simuleren, SQL, meetfouten zoeken, campagnes meten, figuren."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from liftmonitor import plots
from liftmonitor.pipeline import run

if __name__ == "__main__":
    metrics = run()
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
