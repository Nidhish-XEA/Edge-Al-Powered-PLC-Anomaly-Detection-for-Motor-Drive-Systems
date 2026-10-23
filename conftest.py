"""conftest.py – make the project root importable for pytest.

Ensures `src.data.*` is importable from tests without installing the package.
"""
import sys
from pathlib import Path

# Add project root to sys.path so `import src.data.xxx` works.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
