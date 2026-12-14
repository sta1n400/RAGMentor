"""Run or resume the four required comparisons on the 3,219-question set."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    runner = Path(__file__).with_name("run_experiments.py")
    raise SystemExit(subprocess.call([
        sys.executable, "-X", "utf8", str(runner),
        "--knowledge", "full", "--test-set", "full",
        "--run-name", "full3219-four-v2", *sys.argv[1:],
    ]))
