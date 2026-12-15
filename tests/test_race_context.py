"""`race_context`（`D-214`）: DBから見た履歴の健全性、馬ページの全走成績、調教評価。"""

from __future__ import annotations

from datetime import date

import pytest

from tests.conftest import NOW
from umagic.race_context import (
    classify_venue,
    compute_data_health,
    parse_horse_results,
    parse_oikiri,
    summarize_horse_form,
)

HEADER = ["日付", "開催", "天 気", "R", "レース名", "映 像", "頭 数", "枠 番", "馬 番", "オ ッ ズ",
          "人 気", "着 順", "騎手", "斤 量", "距離", "水分量", "馬 場", "馬場 指数", "タイム", "着差",
          "通過", "ペース", "上り", "馬体重"]


def _horse_page(rows: list[dict]) -> str:
    """馬ページの成績表（2026-12時点の列構成）。足りない列は空にする。"""
    th = "".join(f"<th>{h}</th>" for h in HEADER)
    trs = ""
    for r in rows:
        vals = {
            "日付": f'<a href="https://db.netkeiba.com/race/list/x/">{r["date"]}</a>',
            "開催": f'<a href="https://db.netkeiba.com/race/sum/x/">{r["venue"]}</a>',
            "レース名": f'<a href="https://db.netkeiba.com/race/1/" title="x">{r["race"]}</a>',
            "頭 数": str(r.get("n", 16)), "人 気": str(r.get("pop", 1)), "着 順": str(r["finish"]),
            "騎手": f'<a href="https://db.netkeiba.com/jockey/result/recent/05386/">{r.get("jockey", "戸崎圭太")}</a>',
            "距離": r.get("course", "ダ1800"), "馬 場": r.get("cond", "良"),
            "タイム": "1:50.0", "上り": "35.8", "馬体重": "556(+4)",
        }
        tds = "".join(f"<td>{vals.get(h, '')}</td>" for h in HEADER)
        trs += f"<tr>{tds}</tr>"
    return f'<table class="db_h_race_results nk_tb_common"><tr>{th}</tr>{trs}</table>'


ROWS = [
    {"date": "2026/12/06", "venue": "4中京2", "race": "チャンピオンズC(GI)", "finish": 1},
    {"date": "2026/09/30", "venue": "船橋", "race": "日本テレビ盃(JpnII)", "finish": 1},
    {"date": "2026/05/05", "venue": "船橋", "race": "かしわ記念(JpnI)", "finish": 2},
    {"date": "2025/12/29", "venue": "大井", "race": "東京大賞典競走(GI)", "finish": 2},
    {"date": "2025/03/29", "venue": "ドバイ", "race": "ドバイワールドC(GI)", "finish": "中"},
    {"date": "2024/04/27", "venue": "3京都3", "race": "ユニコーンS(GIII)", "finish": 3},
]


@pytest.mark.parametrize("raw,expect", [
    ("4中京2", "JRA"), ("1東京8", "JRA"), ("船橋", "地方"), ("大井", "地方"),
    ("ドバイ", "海外"), ("サウジ", "海外"),
])
def test_classify_venue(raw, expect):
    assert classify_venue(raw) == expect


def test_parse_horse_results_reads_all_venues_newest_first():
    rows = parse_horse_results(_horse_page(list(reversed(ROWS))))  # 古い順で渡しても新しい順に直る
    assert [r["date"] for r in rows] == sorted((r["date"].replace("/", "-") for r in ROWS), reverse=True)
    assert rows[0]["venue_class"] == "JRA" and rows[0]["grade"] == "G1" and rows[0]["finish"] == 1
    assert rows[1]["venue_class"] == "地方" and rows[1]["grade"] == "Jpn2"
    dubai = next(r for r in rows if r["venue"] == "ドバイ")
    assert dubai["venue_class"] == "海外" and dubai["finish"] == "中"  # 数字でない着順はそのまま
    assert rows[0]["course"] == "ダ1800" and rows[0]["condition"] == "良"


def test_parse_horse_results_without_table_is_empty():
    assert parse_horse_results("<html><body>no table</body></html>") == []


def test_summarize_horse_form_flags_non_jra_and_db_gaps():
    rows = parse_horse_results(_horse_page(ROWS))
    s = summarize_horse_form(rows, target_date=date(2026, 12, 27), db_last_start=date(2025, 4, 1), last_n=3)
    assert [x["date"] for x in s["recent"]] == ["2026-12-06", "2026-09-30", "2026-05-05"]
    assert s["n_non_jra_12m"] == 3 and s["non_jra_12m_wins"] == 1  # 船橋2走と大井1走（ドバイは12か月より前）
    # 重賞勝ち（地方交流を含む）。2024-04-27は3着なので入らない
    assert {w["race_name"] for w in s["stakes_wins_24m"]} == {"チャンピオンズC(GI)", "日本テレビ盃(JpnII)"}
    # DBの最終出走が2025-04-01なら、それより後のJRAの走（2026-12-06）はDBに無い走
    assert [m["date"] for m in s["jra_starts_missing_from_db"]] == ["2026-12-06"]


def test_summarize_horse_form_ignores_races_on_or_after_target_date():
    rows = parse_horse_results(_horse_page(ROWS))
    s = summarize_horse_form(rows, target_date=date(2026, 12, 6), db_last_start=date(2026, 12, 6))
    assert s["recent"][0]["date"] == "2026-09-30"  # 当日の走は履歴に入れない
    assert s["jra_starts_missing_from_db"] == []


def test_empty_form_for_a_horse_with_db_history_is_flagged_as_parse_suspect():
    """DBに履歴がある馬の成績表を1走も読めなかったら、ページ構造の変更を疑う（`D-212` と同じ静かな劣化）。"""
    s = summarize_horse_form([], date(2026, 12, 27), date(2026, 12, 6), db_n_starts=5)
    assert s["parse_suspect"] is True and s["n_starts_total"] == 0
    # デビュー前の馬（DBにも履歴なし）なら、空は正常
    assert summarize_horse_form([], date(2026, 12, 27), None, db_n_starts=0)["parse_suspect"] is False


def test_parse_oikiri_reads_comment_and_rank_by_number():
    html = (
        '<table class="race_table_01 OikiriTable"><tr><th>枠</th><th>馬番</th><th>印</th>'
        "<th>馬名</th><th>評価</th><th>映像</th></tr>"
        "<tr><td><span>1</span></td><td>1</td><td><select></select></td>"
        '<td><div class="Horse_Name"><a href="x">ジーティーマイカ</a></div></td><td>好気配</td><td>B</td><td></td></tr>'
        "<tr><td><span>2</span></td><td>3</td><td></td><td>ローズサルーテ</td><td>キビキビ</td><td>A</td><td></td></tr></table>"
    )
    assert parse_oikiri(html) == {1: {"comment": "好気配", "rank": "B"}, 3: {"comment": "キビキビ", "rank": "A"}}
    assert parse_oikiri("<html></html>") == {}


# --- compute_data_health -------------------------------------------------------

def _race(conn, race_id, race_date, n=3):
    conn.execute(
        "INSERT INTO races (race_id, date, course, race_number, distance, surface, n_entries, "
        "n_starters, source, fetched_at) VALUES (?, ?, '中山', ?, 2500, '芝', ?, ?, 'netkeiba_jra', ?)",
        [race_id, race_date, 11, n, n, NOW])


def _runner(conn, race_id, horse_id, number, age=4, status="出走"):
    if not conn.execute("SELECT 1 FROM horses WHERE horse_id=?", [horse_id]).fetchone():
        conn.execute("INSERT INTO horses VALUES (?, 'h', NULL, NULL, NULL, NULL, 'netkeiba_jra', ?)", [horse_id, NOW])
    conn.execute(
        "INSERT INTO runners (race_id, horse_id, number, age, status, source, fetched_at) "
        "VALUES (?, ?, ?, ?, ?, 'netkeiba_jra', ?)", [race_id, horse_id, number, age, status, NOW])


def test_data_health_counts_only_earlier_ran_starts(conn):
    _race(conn, 1, "2026-11-01"); _race(conn, 2, "2026-11-29"); _race(conn, 3, "2026-12-20")
    _race(conn, 100, "2026-12-27")  # 対象
    _runner(conn, 1, 11, 1); _runner(conn, 2, 11, 1); _runner(conn, 3, 11, 1)   # 馬11: 対象日より前に3走
    _runner(conn, 2, 12, 2, status="出走取消")                                   # 馬12: 取消は走っていない
    _runner(conn, 100, 11, 1); _runner(conn, 100, 12, 2, age=5); _runner(conn, 100, 13, 3, age=2)
    h = compute_data_health(conn, 100, date(2026, 12, 27))
    by = {x["number"]: x for x in h["horses"]}
    assert by[1]["n_prior_starts"] == 3 and by[1]["last_start_date"] == "2026-12-20"
    assert by[1]["days_since_last_start"] == 7
    assert by[2]["n_prior_starts"] == 0 and by[3]["n_prior_starts"] == 0
    assert h["zero_history_numbers"] == [2, 3]
    assert h["zero_history_non_debut_age_numbers"] == [2]  # 5歳で履歴ゼロは要注意、2歳は正常
    assert h["db_latest_race_date"] == "2026-12-20" and h["db_stale"] is False


def test_data_health_flags_stale_db(conn):
    _race(conn, 1, "2026-12-13"); _race(conn, 100, "2026-12-27")
    _runner(conn, 1, 11, 1); _runner(conn, 100, 11, 1)
    h = compute_data_health(conn, 100, date(2026, 12, 27))
    assert h["db_days_behind"] == 14 and h["db_stale"] is True  # 12/19〜12/20の結果が入っていない
