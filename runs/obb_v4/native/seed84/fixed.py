import sys
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[1] / "head"))
import validate_640
from ultralytics.utils import torch_utils

torch_utils.NUM_THREADS = 4
validate_640.OUT = out
validate_640.CANDIDATES = {"native84": out / "train/weights/last.pt"}
validate_640.main()
