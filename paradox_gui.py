"""Interactive portal-paradox explorer. Run `python paradox_gui.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from portal_gravity.gui import main  # noqa: E402

if __name__ == "__main__":
    main()
