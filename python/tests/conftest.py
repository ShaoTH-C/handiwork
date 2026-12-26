import sys
from pathlib import Path

HERE = Path(__file__).parents[1]
# without a compiled module in the tree the installed package is tested
if any((HERE / "handiwork" / name).exists() for name in ("_core.pyd", "_core.abi3.so")):
    sys.path.insert(0, str(HERE))
