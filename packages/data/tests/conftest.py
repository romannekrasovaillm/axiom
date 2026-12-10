import sys
from pathlib import Path

HERE = Path(__file__).resolve()
for src in (HERE.parents[1] / "src", HERE.parents[2] / "slm" / "src"):
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
