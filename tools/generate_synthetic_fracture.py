"""Command-line wrapper for :mod:`pengwin_reduction.synthetic_fracture`.

This wrapper also works directly from a repository checkout before an editable
install has been performed.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.synthetic_fracture import main


if __name__ == "__main__":
    main()
