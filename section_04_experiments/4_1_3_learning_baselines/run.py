"""Run the recorded learning protocol; see this directory's README."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from protocol_entrypoint import run_protocol

if __name__ == "__main__":
    raise SystemExit(run_protocol("learning"))
