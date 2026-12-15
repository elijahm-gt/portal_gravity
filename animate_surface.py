"""Planet-surface animation with portals. Run `python animate_surface.py --help`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from portal_gravity.cli import animate_main  # noqa: E402

if __name__ == "__main__":
    animate_main()
