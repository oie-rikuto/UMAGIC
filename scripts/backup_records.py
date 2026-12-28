"""予想の記録を、個人のiCloud Driveへ写す（`D-219`）。記録のたびに自動でも動く。

使い方: .venv/bin/python scripts/backup_records.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from umagic.backup import backup_records  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(backup_records(ROOT / "data"), ensure_ascii=False, indent=2))
