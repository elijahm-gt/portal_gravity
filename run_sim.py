"""Static FEA gravity plot with portals. Run `python run_sim.py --help`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from portal_gravity.cli import static_main  # noqa: E402

if __name__ == "__main__":
    static_main()
