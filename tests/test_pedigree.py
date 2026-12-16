"""`pedigree`（`D-215`）: 血統の取得順・書き込み・予測時の補完。

2026-12時点で、2025年以降にデビューした馬9,810頭の血統が空のまま予測していた（`Q-052`）。
実データを要さない。
"""

from __future__ import annotations

import http.client
from datetime import date, datetime, timezone

import duckdb
import pytest

from tests.conftest import NOW
from umagic import inference
from umagic.ops_schema import create_ops_schema
from umagic.pedigree import (
    PedigreeResult,
    apply_results,
    connect_with_retry,
    fetch_one,
    fetch_pedigree_for_keys,
    keys_without_pedigree,
    pedigree_for_entries,
    pending_horses,
)
from umagic.schema import create_schema
from umagic.sources.base import ParsedShutuba, RawPage

SRC = "netkeiba_jra"
TODAY = date(2026, 12, 15)


def _race(conn, race_id, race_date, grade=None):
    conn.execute(
        "INSERT INTO races (race_id, date, course, race_number, distance, surface, grade, n_entries, "
        "n_starters, source, fetched_at) VALUES (?, ?, '中山', 11, 2500, '芝', ?, 1, 1, ?, ?)",
        [race_id, race_date, grade, SRC, NOW])


def _horse(conn, horse_id, key, *, sire_id=None):
    conn.execute("INSERT INTO horses VALUES (?, ?, NULL, ?, NULL, NULL, ?, ?)",
                 [horse_id, f"馬{horse_id}", sire_id, SRC, NOW])
    conn.execute("INSERT INTO source_ids VALUES ('horse', ?, ?, ?, ?)", [horse_id, SRC, key, NOW])


def _run(conn, race_id, horse_id, number=1):
    conn.execute(
        "INSERT INTO runners (race_id, horse_id, number, age, status, source, fetched_at) "
        "VALUES (?, ?, ?, 4, '出走', ?, ?)", [race_id, horse_id, number, SRC, NOW])


def _seed_order(conn):
    _race(conn, 1, "2026-12-06", "G2"); _race(conn, 2, "2026-12-13"); _race(conn, 3, "2020-01-05", "G1")
    _race(conn, 4, "2019-06-01")
    for hid in (1, 2, 3, 4):
        _horse(conn, hid, f"K{hid}")
    _run(conn, 1, 1); _run(conn, 2, 2); _run(conn, 3, 3); _run(conn, 4, 4)


def test_pending_horses_by_id(conn):
    _seed_order(conn)
    assert [h for h, _ in pending_horses(conn, order="id", today=TODAY)] == [1, 2, 3, 4]


def test_pending_horses_recent_tiers(conn):
    _race(conn, 1, "2026-12-06", "G2"); _race(conn, 2, "2026-12-13"); _race(conn, 3, "2020-01-05", "G1")
    _race(conn, 4, "2019-06-01"); _race(conn, 5, "2026-11-01")
    for hid in (1, 2, 3, 4, 5):
        _horse(conn, hid, f"K{hid}")
    _run(conn, 4, 1)  # 馬1: 古い非重賞だけ → 層2
    _run(conn, 2, 2)  # 馬2: 直近・非重賞 → 層1
    _run(conn, 3, 3)  # 馬3: 古い重賞 → 層2（重賞でも古ければ後ろ）
    _run(conn, 1, 4)  # 馬4: 直近の重賞 → 層0
    _run(conn, 5, 5)  # 馬5: 直近・非重賞 → 層1（馬2より古い）
    got = [h for h, _ in pending_horses(conn, order="recent", today=TODAY)]
    assert got == [4, 2, 5, 3, 1]


def test_pending_horses_skips_fetched_and_rejects_bad_order(conn):
    _seed_order(conn)
    apply_results(conn, [PedigreeResult(2, "K2", "ok", NOW, ped={"sire_key": "S", "dam_key": "D", "damsire_key": "DS"})])
    assert [h for h, _ in pending_horses(conn, today=TODAY)] == [1, 3, 4]
    with pytest.raises(ValueError):
        pending_horses(conn, order="bogus")


def test_apply_results_writes_horses_ancestors_and_log(conn):
    _seed_order(conn)
    ped = {"sire_key": "S1", "dam_key": "D1", "damsire_key": "DS1"}
    apply_results(conn, [
        PedigreeResult(1, "K1", "ok", NOW, ped=ped),
        PedigreeResult(2, "K2", "unparsed", NOW, ped={"sire_key": None, "dam_key": None, "damsire_key": None}),
        PedigreeResult(3, "K3", "http_error", NOW, detail="timeout"),
    ])
    sire, dam, damsire = conn.execute("SELECT sire_id, dam_id, damsire_id FROM horses WHERE horse_id = 1").fetchone()
    assert None not in (sire, dam, damsire) and len({sire, dam, damsire}) == 3
    keys = dict(conn.execute("SELECT internal_id, source_key FROM source_ids WHERE source_key IN ('S1','D1','DS1')").fetchall())
    assert keys[sire] == "S1" and keys[dam] == "D1" and keys[damsire] == "DS1"
    assert conn.execute("SELECT sire_id FROM horses WHERE horse_id = 2").fetchone() == (None,)
    assert conn.execute("SELECT COUNT(*) FROM rejected_rows WHERE reason = 'pedigree_unparsed'").fetchone() == (1,)
    outcomes = dict(conn.execute("SELECT source_key, outcome FROM fetch_log WHERE page_kind = 'horse_ped'").fetchall())
    assert outcomes == {"K1": "ok", "K2": "ok", "K3": "http_error"}  # 解釈できなかった馬は引き直さない


def test_apply_results_rolls_back_on_failure(conn):
    _seed_order(conn)
    bad = PedigreeResult(1, "K1", "ok", NOW, ped=None)  # ped が無いと例外
    with pytest.raises(Exception):
        apply_results(conn, [PedigreeResult(2, "K2", "http_error", NOW, detail="x"), bad])
    assert conn.execute("SELECT COUNT(*) FROM fetch_log").fetchone() == (0,)


# --- 取得（偽のfetcher） -------------------------------------------------------

def _ped_body(sire, dam, damsire):
    cells = "".join(
        f'<td rowspan="{rs}" class="b_ml"><a href="https://db.netkeiba.com/horse/{k}/">x</a></td>'
        for rs, k in [(16, sire), (8, "x1"), (16, dam), (8, damsire)])
    return (f'<html><head><meta charset="utf-8"></head><body><table class="blood_table detail"><tr>{cells}'
            "</tr></table></body></html>").encode("utf-8")


class FakeFetcher:
    def __init__(self, bodies):
        self.bodies, self.calls = bodies, []

    def get(self, url, *, source, page_kind, source_key, **_):
        self.calls.append(source_key)
        return RawPage(source=source, page_kind=page_kind, source_key=source_key, url=url,
                       body=self.bodies[source_key], encoding="unknown", fetched_at=NOW, from_cache=False)


def test_fetch_pedigree_for_keys_found_and_failed():
    f = FakeFetcher({"A": _ped_body("SA", "DA", "XA"), "B": b"<html>no table</html>"})
    found, remaining, errors = fetch_pedigree_for_keys(f, ["A", "B"])
    assert found == {"A": {"sire_key": "SA", "dam_key": "DA", "damsire_key": "XA"}}
    assert remaining == [] and list(errors) == ["B"]


class _RaisingFetcher:
    def __init__(self, exc):
        self.exc = exc

    def get(self, *a, **k):
        raise self.exc


@pytest.mark.parametrize("exc", [
    http.client.IncompleteRead(b"x" * 100),      # chunk途中の切断。OSErrorではない
    http.client.RemoteDisconnected("closed"),
    TimeoutError("The read operation timed out"),
])
def test_fetch_one_turns_network_errors_into_http_error(exc):
    res = fetch_one(_RaisingFetcher(exc), 1, "K1")
    assert res.outcome == "http_error" and type(exc).__name__ in res.detail


def test_fetch_pedigree_for_keys_stops_at_budget_and_resumes():
    f = FakeFetcher({k: _ped_body(f"S{k}", f"D{k}", f"X{k}") for k in "ABCD"})
    ticks = iter([0.0, 1.0, 2.0, 100.0])  # 開始・A前・B前は予算内、C前で時間切れ
    found, remaining, _ = fetch_pedigree_for_keys(f, list("ABCD"), time_budget_sec=50, clock=lambda: next(ticks))
    assert set(found) == {"A", "B"} and remaining == ["C", "D"]
    found2, remaining2, _ = fetch_pedigree_for_keys(f, remaining)
    assert set(found2) == {"C", "D"} and remaining2 == []


# --- 本番DBに対する読み取りと、予測時の重ね合わせ -----------------------------------------

@pytest.fixture()
def prod_db(tmp_path, monkeypatch):
    path = tmp_path / "prod.duckdb"
    c = duckdb.connect(str(path))
    create_schema(c); create_ops_schema(c)
    # 馬1: 血統あり / 馬2: 血統なし（既知） / 馬3は出馬表だけに居る（DBに居ない）
    _horse(c, 1, "H1", sire_id=900)
    _horse(c, 2, "H2")
    c.execute("INSERT INTO source_ids VALUES ('horse', 900, ?, 'SIRE_KNOWN', ?)", [SRC, NOW])
    _race(c, 1, "2026-11-01")
    _run(c, 1, 1); _run(c, 1, 2, 2)
    c.close()
    monkeypatch.setattr(inference, "PROD_DB_PATH", str(path))
    return str(path)


def _shutuba(keys):
    race = {
        "race_id": 202606050811, "date": date(2026, 12, 27), "course": "中山", "race_number": 11,
        "title": "テスト", "grade": "G1", "surface": "芝", "direction": "右", "distance": 2500,
        "weather": "晴", "track_condition": "良", "post_time": "15:25", "race_class": "オープン",
        "weight_rule": "別定", "meeting_no": 5, "meeting_day": 8, "n_entries": len(keys),
    }
    entries = [{
        "number": i, "frame": i, "horse_source_key": k, "horse_name": f"馬{k}", "sex": "牡", "age": 3,
        "weight_carried": 56.0, "jockey_source_key": "J", "jockey_name": "騎手",
        "trainer_source_key": "T", "trainer_name": "調教師", "affiliation": "東",
        "horse_weight": 480, "weight_diff": 0,
    } for i, k in enumerate(keys, start=1)]
    return ParsedShutuba(race=race, entries=entries)


def test_keys_without_pedigree_includes_unknown_horses(prod_db):
    assert keys_without_pedigree(prod_db, ["H1", "H2", "NEW"]) == ["H2", "NEW"]
    assert keys_without_pedigree(prod_db, []) == []


def test_pedigree_for_entries_reports_numbers(prod_db):
    f = FakeFetcher({"H2": _ped_body("SIRE_KNOWN", "DM", "DS"), "NEW": b"<html>x</html>"})
    ped, info = pedigree_for_entries(f, prod_db, _shutuba(["H1", "H2", "NEW"]))
    assert list(ped) == ["H2"]
    assert info["needed_numbers"] == [2, 3] and info["filled_numbers"] == [2]
    assert info["remaining_numbers"] == [] and list(info["failed"]) == [3]
    assert "H1" not in f.calls  # 血統がある馬は取りに行かない


def test_build_overlay_overrides_pedigree_without_touching_prod(prod_db):
    """既知で血統が空の馬は、本番を書き換えずビュー上で上書きする。DBに居ない馬は新規として足す。"""
    pedigree = {
        "H2": {"sire_key": "SIRE_KNOWN", "dam_key": "NEW_DAM", "damsire_key": "NEW_DS"},
        "NEW": {"sire_key": "NEW_SIRE", "dam_key": "NEW_DAM", "damsire_key": "NEW_DS"},
    }
    conn = duckdb.connect(":memory:")
    rid = inference.build_overlay(conn, _shutuba(["H1", "H2", "NEW"]), pedigree=pedigree)
    rows = {r[0]: r[1:] for r in conn.execute(
        "SELECT h.horse_id, h.name, h.sire_id, h.dam_id, h.damsire_id FROM runners t "
        "JOIN horses h ON h.horse_id = t.horse_id WHERE t.race_id = ? ORDER BY t.number", [rid]).fetchall()}
    assert rows[1][1] == 900                         # 血統ありの馬はそのまま
    assert rows[2][0] == "馬2" and rows[2][1] == 900  # 既知の馬: 名前は本番のまま、父だけ上書き
    new_id = max(rows)
    assert rows[new_id][1] is not None and rows[new_id][2] == rows[2][2] and rows[new_id][3] == rows[2][3]
    assert len({rows[2][2], rows[2][3], rows[new_id][1], 900}) == 4  # 一時IDが衝突しない
    # horses ビューで同じ horse_id が二重にならない
    assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT horse_id) FROM horses").fetchone()[0] == \
        conn.execute("SELECT COUNT(DISTINCT horse_id) FROM horses").fetchone()[0]
    conn.close()
    prod = duckdb.connect(prod_db, read_only=True)
    assert prod.execute("SELECT sire_id FROM horses WHERE horse_id = 2").fetchone() == (None,)
    prod.close()


def test_build_overlay_without_pedigree_is_unchanged(prod_db):
    conn = duckdb.connect(":memory:")
    rid = inference.build_overlay(conn, _shutuba(["H1", "H2", "NEW"]))
    got = dict(conn.execute(
        "SELECT t.number, h.sire_id FROM runners t JOIN horses h USING (horse_id) WHERE t.race_id = ?", [rid]).fetchall())
    assert got == {1: 900, 2: None, 3: None}
    conn.close()


def test_data_health_lists_numbers_without_pedigree(prod_db):
    from umagic.race_context import compute_data_health
    pedigree = {"H2": {"sire_key": "SIRE_KNOWN", "dam_key": "DM", "damsire_key": "DS"}}
    conn = duckdb.connect(":memory:")
    rid = inference.build_overlay(conn, _shutuba(["H1", "H2", "NEW"]), pedigree=pedigree)
    h = compute_data_health(conn, rid, date(2026, 12, 27))
    assert h["pedigree_missing_numbers"] == [3]  # 補った馬2は含まれず、補えなかった馬3だけ
    conn.close()


def test_connect_with_retry_waits_for_another_process(tmp_path):
    """DuckDBのロックはプロセス間のもの（同一プロセス内では別の例外になる）なので、サブプロセスで握る。"""
    import subprocess, sys
    path = str(tmp_path / "locked.duckdb")
    duckdb.connect(path).close()
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import duckdb, sys, time; c = duckdb.connect(sys.argv[1]); print('ready', flush=True); time.sleep(1.5)",
         path], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ready"
        with pytest.raises(RuntimeError, match="ロック"):
            connect_with_retry(path, read_only=True, attempts=1)
        c = connect_with_retry(path, read_only=True, attempts=40, wait_sec=0.1)  # 1.5秒後に取れる
        c.close()
    finally:
        holder.wait(timeout=10)
