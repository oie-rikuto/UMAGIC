"""作り直せない記録を、このMacの外へ写す（`D-219`）。

DBと推論キャッシュは取り直し・再学習で戻せるが、発走前に書いた予想は戻せない。
`data/` はgitの対象外（`D-014`）なので、個人のiCloud Driveに写しを置く。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

DEFAULT_BACKUP_DIR = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/UMAGIC_backup"

# `data/` 直下の、記録そのものと、記録に使う未追跡のスクリプト
BACKUP_PATTERNS = ("predictions_log.jsonl", "pattern_b_log.*", "d208_*.py", "d208_spec*.json")


def backup_records(data_dir: Path, dest: Path = DEFAULT_BACKUP_DIR) -> dict:
    """変わったファイルだけを写す。

    記録は追記しかしない。写しの続きになっていないファイル（消えた行がある、書き換わった）は、
    古い写しを時刻つきの名前で残してから置き換える。**壊れた記録で、良い写しを上書きしないため。**
    """
    if not dest.parent.is_dir():
        raise FileNotFoundError(f"バックアップ先の親フォルダがありません: {dest.parent}")
    dest.mkdir(exist_ok=True)
    copied, kept_old = [], []
    for src in sorted({p for pattern in BACKUP_PATTERNS for p in data_dir.glob(pattern)}):
        new = src.read_bytes()
        target = dest / src.name
        if target.exists():
            old = target.read_bytes()
            if old == new:
                continue
            if not new.startswith(old):
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                target.rename(dest / f"{src.stem}.{stamp}{src.suffix}")
                kept_old.append(src.name)
        tmp = dest / f".{src.name}.tmp"
        tmp.write_bytes(new)
        tmp.replace(target)
        copied.append(src.name)
    return {"dest": str(dest), "copied": copied, "kept_old": kept_old}


def try_backup_records(data_dir: Path, dest: Path = DEFAULT_BACKUP_DIR) -> dict:
    """記録の直後に呼ぶ用。写せなくても、記録そのものは成功させる。"""
    try:
        return backup_records(data_dir, dest)
    except OSError as e:
        return {"error": f"{type(e).__name__}: {e}"}
