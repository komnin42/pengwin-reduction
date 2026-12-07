"""Generate a run of 2D fracture puzzles (same as ``python -m pengwin_reduction.puzzle2d``).

    python scripts/2D_case_generation/puzzle_generator.py jagged --n 50 --fragments 3 4 --faces
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pengwin_reduction.puzzle2d.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
