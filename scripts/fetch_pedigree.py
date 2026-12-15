#!/usr/bin/env python3
"""血統の取得（`D-050`・`D-215`）。

`horses` に行がある馬について `horse_ped` ページを引き、
`sire_id` / `dam_id` / `damsire_id` を埋める。

**取り込みのたびに新しい馬が増えるので、`ingest_range.py` の後に毎回走らせること**
（2026-08に1度走らせたきりで、2025〜2026年の馬9,810頭が空のまま残った。`Q-052`）。

`D-014` 条件2 により1リクエスト5秒。2〜3年分の約21,000頭で約29時間かかる。
中断しても `fetch_log` から再開できる（`outcome='ok'` の馬を引き直さない）。

**DBは取得の間ずっと開かない。** `--flush-every` 頭ごとに短く開いて書き、すぐ閉じる
（長く握ると、MCPサーバーや `auto_predict.py` が本番DBを読めなくなる。`D-215`）。
ロックがぶつかったときは待って開き直す。

使い方:
    uv run python scripts/fetch_pedigree.py --db data/umagic.duckdb --order recent
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from umagic.cache import LocalCacheFetcher, RobotsDisallowed
from umagic.pedigree import (
    PedigreeResult, apply_results, connect_with_retry, fetch_one, pending_horses,
)

UA = "UMAGIC-dev/0.1 (personal research; contact: repository owner)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="data/umagic.duckdb")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--sleep", type=float, default=5.0,
                    help="D-014 条件2。5.0未満は指定できない")
    ap.add_argument("--limit", type=int, default=None, help="動作確認用の件数上限")
    ap.add_argument("--order", choices=("id", "recent"), default="recent",
                    help="recent: 直近180日に走った重賞経験馬 → 直近180日に走った馬 → それ以外")
    ap.add_argument("--flush-every", type=int, default=25,
                    help="何頭ごとにDBへ書くか（既定25頭≒2分）。小さいほどロックの占有が短く、再開の取りこぼしも減る")
    args = ap.parse_args()

    conn = connect_with_retry(args.db, read_only=True)
    try:
        targets = pending_horses(conn, order=args.order)
    finally:
        conn.close()
    if args.limit:
        targets = targets[:args.limit]
    print(f"[開始] 未取得 {len(targets)} 頭（order={args.order}）", flush=True)

    fetcher = LocalCacheFetcher(cache_dir=Path(args.cache_dir), user_agent=UA,
                               min_interval=args.sleep)
    counts: Counter[str] = Counter()
    buffer: list[PedigreeResult] = []

    def flush(*, final: bool = False) -> None:
        """DBに書く。ロックが取れない間（取り込みが長く握っているときなど）は、取得を止めずに
        バッファへ貯めて次の機会に回す。終了時だけは30分待つ。"""
        if not buffer:
            return
        try:
            wconn = connect_with_retry(args.db, attempts=900 if final else 3)
        except RuntimeError as e:
            print(f"  [待機] DBに書けないためバッファ {len(buffer)} 件を保持: {e}", flush=True)
            return
        try:
            apply_results(wconn, buffer)
        finally:
            wconn.close()
        buffer.clear()

    rc = 0
    try:
        for i, (horse_id, key) in enumerate(targets, start=1):
            try:
                res = fetch_one(fetcher, horse_id, key)
            except RobotsDisallowed as e:
                print(f"[中断] {e}", file=sys.stderr, flush=True)
                rc = 2
                break
            counts[res.outcome] += 1
            if res.outcome == "http_error":
                print(f"  [http_error] {key}: {res.detail}", flush=True)
            buffer.append(res)
            if len(buffer) % args.flush_every == 0:
                flush()
            if i % 200 == 0:
                print(f"[{i}/{len(targets)}] ok={counts['ok']} unparsed={counts['unparsed']} "
                      f"error={counts['http_error'] + counts['parse_error']}", flush=True)
    except KeyboardInterrupt:
        print("[中断] KeyboardInterrupt。取得済みの分を書いて終わります", file=sys.stderr, flush=True)
        rc = 130
    finally:
        flush(final=True)

    print(f"\n完了: ok={counts['ok']} unparsed={counts['unparsed']} "
          f"http_error={counts['http_error']} parse_error={counts['parse_error']}", flush=True)

    conn = connect_with_retry(args.db, read_only=True)
    try:
        filled = conn.execute("SELECT COUNT(sire_id), COUNT(*) FROM horses").fetchone()
    finally:
        conn.close()
    print(f"血統が埋まった馬: {filled[0]} / {filled[1]}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
