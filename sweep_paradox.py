"""Portal-paradox sweep over exit-portal heights. Run `python sweep_paradox.py --help`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from portal_gravity.cli import sweep_main  # noqa: E402

if __name__ == "__main__":
    sweep_main()
