"""RoboDuck VLA training package. Contract, preprocessing and augmentation come from data_collect_sim/duckrt."""
import sys
from pathlib import Path

DCS = Path(__file__).resolve().parents[2] / "data_collect_sim"
if str(DCS) not in sys.path:
    sys.path.insert(0, str(DCS))
