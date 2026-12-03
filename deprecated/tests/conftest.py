"""Put ``deprecated/`` on ``sys.path`` so ``maze_pilot`` resolves to the legacy package."""

from __future__ import annotations

import sys
from pathlib import Path

_DEPRECATED = Path(__file__).resolve().parents[1]
_path = str(_DEPRECATED)
if _path not in sys.path:
    sys.path.insert(0, _path)
