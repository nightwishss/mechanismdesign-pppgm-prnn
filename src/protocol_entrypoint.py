"""Section entry points using the recorded experimental budgets.

This wrapper chooses a protocol and output directory; numerical training and
assessment are delegated unchanged to run_experiments.py.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_protocol(suite, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Run the recorded {suite} protocol. Results are written to runs/ by default.",
        epilog="For exploratory budget changes, use src/run_experiments.py with a fresh --output directory.")
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    destination = args.output.expanduser().resolve()
    reference = (ROOT / "results" / "reference").resolve()
    if destination == reference or reference in destination.parents:
        parser.error("--output must be separate from the archived results/reference directory")
    budgets = ["--threads", "1", "--seeds", "0,1,2", "--steps", "1000",
               "--train-size", "2000", "--val-size", "256", "--test-size", "300",
               "--batch-size", "64", "--eval-profiles", "128", "--eval-agents", "20",
               "--eval-steps", "50", "--eval-lr", "0.05", "--eval-restarts", "4",
               "--eval-candidates", "32", "--eval-batch-size", "16", "--agent-batch-size", "4"]
    if suite == "scale":
        budgets += ["--seeds", "0", "--steps-3d", "1200", "--batch-size", "1"]
    elif suite == "learning":
        budgets += ["--learning-steps", "1000", "--constant-steps", "300"]
    elif suite == "phantom":
        budgets += ["--phantom-steps", "500", "--phantom-count", "2"]
    elif suite not in {"main", "evaluate", "smoke"}:
        raise ValueError(f"Unknown section protocol: {suite}")
    # The runner defines a separate, deliberately tiny smoke protocol and places
    # those outputs below output/smoke; it never replaces formal experiment rows.
    command = [sys.executable, str(ROOT / "src" / "run_experiments.py"),
               "--suite", suite, "--device", args.device, "--output", str(destination), *budgets]
    return subprocess.call(command, cwd=ROOT)
