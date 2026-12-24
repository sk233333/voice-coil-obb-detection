"""Independent seed-84 repeat with the frozen v2 training-set difficulty scores."""
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
import train_native as base

base.WORK = out
base.RUN = out / "train"
base.SEED = 84
base.inspect_train = lambda: json.loads((out.parent / "train_scores.json").read_text())
base.run()
