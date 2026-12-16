"""血統（`sire_id`/`dam_id`/`damsire_id`）の取得と適用（`D-050`・`D-215`）。

`scripts/fetch_pedigree.py`（まとめて補う）と、`predict_race` 系（出走馬だけ予測の直前に補う）の
両方が使う。

**取り込みのたびに新しい馬が増えるので、`fetch_pedigree.py` は取り込み後に毎回走らせる前提。**
2026-08に1度走らせたきり、2025〜2026年の馬9,810頭が空のままだった（`Q-052`・`D-215`）。
"""

from __future__ import annotations

import http.client
import time
import urllib.error
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import duckdb

from umagic.cache import RobotsDisallowed
from umagic.ids import resolve
from umagic.ops_schema import record_fetch
from umagic.sources.netkeiba import SOURCE, parse_pedigree, url_for

# 取得の優先度（`order="recent"`）。直近に重賞を走った馬ほど、近いうちに重賞へ出てくる
RECENT_DAYS = 180
GRADED = ("G1", "G2", "G3")


def connect_with_retry(
    db_path: str, *, read_only: bool = False, attempts: int = 30, wait_sec: float = 2.0,
) -> duckdb.DuckDBPyConnection:
    """DuckDBは1プロセスしか書き込めず、書き込み中は他のプロセスが読み取り専用でも開けない。

    `fetch_pedigree.py` を長時間回しながら、MCPサーバーや `auto_predict.py` が同じDBを読むので、
    どちらも**短く開いて閉じる**。ぶつかったときは待って開き直す。
    """
    last: Exception | None = None
    for i in range(attempts):
        try:
            return duckdb.connect(db_path, read_only=read_only)
        except duckdb.IOException as e:  # "Could not set lock on file ..."
            last = e
            if i < attempts - 1:
                time.sleep(wait_sec)
    raise RuntimeError(f"DBのロックを取れませんでした（{attempts}回）: {last}")


def pending_horses(
    conn: duckdb.DuckDBPyConnection, *, order: str = "id", today: date | None = None,
) -> list[tuple[int, str]]:
    """血統が未取得の馬を (horse_id, source_key) で返す。

    `fetch_log` に `page_kind='horse_ped'` かつ `outcome='ok'` で残っている馬は
    再取得しない。血統3列が `NULL` のままでも、ページを引いた結果として
    そうなった馬（`pedigree_unparsed`）を引き直さないため。

    `order="recent"` は、(0) 直近180日に走った重賞経験馬、(1) 直近180日に走った馬、
    (2) それ以外、の順に、各層では最終出走が新しい馬から並べる。
    """
    if order not in ("id", "recent"):
        raise ValueError(f"order は 'id' か 'recent' です: {order!r}")
    since = (today or date.today()) - timedelta(days=RECENT_DAYS)
    graded = ", ".join(f"'{g}'" for g in GRADED)
    order_by = (
        "h.horse_id" if order == "id" else
        "CASE WHEN a.last_run >= ? AND a.graded THEN 0 WHEN a.last_run >= ? THEN 1 ELSE 2 END, "
        "a.last_run DESC NULLS LAST, h.horse_id"
    )
    params = [] if order == "id" else [since, since]
    return conn.execute(
        f"""
        SELECT h.horse_id, si.source_key
        FROM horses h
        JOIN source_ids si
          ON si.entity_type = 'horse' AND si.internal_id = h.horse_id
         AND si.source = h.source
        LEFT JOIN (
            SELECT ru.horse_id, MAX(r.date) AS last_run,
                   BOOL_OR(r.grade IN ({graded})) AS graded
            FROM runners ru JOIN races r USING (race_id)
            GROUP BY ru.horse_id
        ) a ON a.horse_id = h.horse_id
        WHERE NOT EXISTS (
            SELECT 1 FROM fetch_log fl
            WHERE fl.page_kind = 'horse_ped'
              AND fl.source_key = si.source_key
              AND fl.outcome = 'ok'
        )
        ORDER BY {order_by}
        """,
        params,
    ).fetchall()


@dataclass
class PedigreeResult:
    """1頭ぶんの取得結果。DBに書くのは `apply_results` で、まとめて書く。"""
    horse_id: int
    key: str
    outcome: str                 # "ok" | "unparsed" | "http_error" | "parse_error"
    fetched_at: datetime
    ped: dict | None = None
    detail: str | None = None


def fetch_one(fetcher, horse_id: int, key: str) -> PedigreeResult:
    """`horse_ped` ページを取得して読む。`RobotsDisallowed` だけは呼び出し側へ上げる。"""
    url = url_for(key, "horse_ped")
    try:
        page = fetcher.get(url, source=SOURCE, page_kind="horse_ped", source_key=key)
    except RobotsDisallowed:
        raise
    # `IncompleteRead`（chunk途中で切断）は `OSError` ではなく `http.client.HTTPException` の系統。
    # 7,600頭目で素通りして、13時間のバックフィルが落ちた（`D-215`）
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError,
            http.client.HTTPException) as e:
        return PedigreeResult(horse_id, key, "http_error", datetime.now(timezone.utc),
                              detail=f"{type(e).__name__}: {e}")
    try:
        ped = parse_pedigree(page)
    except Exception as e:  # noqa: BLE001
        return PedigreeResult(horse_id, key, "parse_error", page.fetched_at, detail=str(e))
    outcome = "ok" if ped["sire_key"] is not None else "unparsed"
    return PedigreeResult(horse_id, key, outcome, page.fetched_at, ped=ped)


def apply_results(conn: duckdb.DuckDBPyConnection, results: list[PedigreeResult]) -> None:
    """取得結果を `horses`・`fetch_log`・`rejected_rows` へ書く。1回のトランザクション。"""
    conn.execute("BEGIN")
    try:
        for r in results:
            url = url_for(r.key, "horse_ped")
            if r.outcome in ("ok", "unparsed"):
                ids = {
                    role: (resolve(conn, "horse", SOURCE, k, r.fetched_at) if k else None)
                    for role, k in (("sire", r.ped["sire_key"]), ("dam", r.ped["dam_key"]),
                                    ("damsire", r.ped["damsire_key"]))
                }
                conn.execute(
                    "UPDATE horses SET sire_id = ?, dam_id = ?, damsire_id = ? WHERE horse_id = ?",
                    [ids["sire"], ids["dam"], ids["damsire"], r.horse_id],
                )
                if r.outcome == "unparsed":
                    # ページは引けたが血統表を解釈できなかった。D-050 により推測で補わない
                    conn.execute(
                        "INSERT INTO rejected_rows VALUES (?, ?, NULL, 'pedigree_unparsed', NULL, ?)",
                        [SOURCE, r.key, r.fetched_at],
                    )
                record_fetch(conn, url=url, source=SOURCE, page_kind="horse_ped",
                             source_key=r.key, http_status=200, outcome="ok",
                             detail=None, fetched_at=r.fetched_at)
            else:
                record_fetch(conn, url=url, source=SOURCE, page_kind="horse_ped",
                             source_key=r.key,
                             http_status=None if r.outcome == "http_error" else 200,
                             outcome=r.outcome, detail=r.detail, fetched_at=r.fetched_at)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


# ---------------------------------------------------------------------------
# 予測の直前に、出走馬の血統だけを補う（`D-215`）
# ---------------------------------------------------------------------------

def keys_without_pedigree(db_path: str, keys: list[str]) -> list[str]:
    """`keys`（netkeibaの馬ID）のうち、DBに血統（`sire_id`）が無い馬。DBに居ない馬も含む。"""
    keys = list(dict.fromkeys(keys))
    if not keys:
        return []
    conn = connect_with_retry(db_path, read_only=True)
    try:
        have = {
            r[0] for r in conn.execute(
                """
                SELECT si.source_key FROM source_ids si
                JOIN horses h ON h.horse_id = si.internal_id AND h.source = si.source
                WHERE si.entity_type = 'horse' AND si.source_key = ANY(?)
                  AND h.sire_id IS NOT NULL
                """,
                [keys],
            ).fetchall()
        }
    finally:
        conn.close()
    return [k for k in keys if k not in have]


def fetch_pedigree_for_keys(
    fetcher, keys: list[str], *, time_budget_sec: float = 60.0, clock=time.monotonic,
) -> tuple[dict[str, dict], list[str], dict[str, str]]:
    """出走馬の血統ページを取得する。DBは書き換えない。

    戻り値: (馬ID → {sire_key, dam_key, damsire_key}, 時間切れで未取得の馬ID, 馬ID → 失敗の理由)。
    取得済みのページは `fetcher` のキャッシュから即座に返る。**`remaining` が空になるまで同じ
    引数で呼び直せる**（`horse_form` と同じ使い方）。父を読めなかった馬は `found` に入れない。
    """
    found: dict[str, dict] = {}
    errors: dict[str, str] = {}
    start = clock()
    for i, key in enumerate(keys):
        if clock() - start >= time_budget_sec:
            return found, list(keys[i:]), errors
        try:
            res = fetch_one(fetcher, 0, key)
        except RobotsDisallowed as e:
            errors[key] = f"robots.txt拒否: {e}"
            continue
        if res.outcome == "ok":
            found[key] = {k: res.ped[k] for k in ("sire_key", "dam_key", "damsire_key")}
        else:
            errors[key] = res.detail or "血統表を解釈できなかった（pedigree_unparsed）"
    return found, [], errors


def pedigree_for_entries(
    fetcher, db_path: str, shutuba, *, time_budget_sec: float = 60.0,
) -> tuple[dict[str, dict], dict]:
    """出馬表の馬のうち、DBに血統が無い馬の血統を取得して返す（`build_overlay(pedigree=)` に渡す）。

    戻り値の2つ目は報告用: `needed_numbers`（空だった馬）・`filled_numbers`（今回補えた馬）・
    `remaining_numbers`（時間切れで未取得。**空になるまで同じ引数で呼び直す**）・
    `failed`（馬番 → 理由）。1頭5秒（`D-014`）なので、16頭で最大約80秒。
    """
    number_of = {e["horse_source_key"]: int(e["number"]) for e in shutuba.entries}
    needing = keys_without_pedigree(db_path, list(number_of))
    found, remaining, errors = fetch_pedigree_for_keys(
        fetcher, needing, time_budget_sec=time_budget_sec)
    info = {
        "needed_numbers": sorted(number_of[k] for k in needing),
        "filled_numbers": sorted(number_of[k] for k in found),
        "remaining_numbers": sorted(number_of[k] for k in remaining),
        "failed": {number_of[k]: v for k, v in errors.items()},
    }
    return found, info
