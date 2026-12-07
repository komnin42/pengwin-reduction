"""Command-line wrapper for :mod:`pengwin_reduction.case_generation_3d`.

This wrapper also works directly from a repository checkout before an editable
install has been performed.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.case_generation_3d.command_line_runner import main


if __name__ == "__main__":
    main()
