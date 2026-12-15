"""`002-loader.md` の単体テスト観点1〜10e、および day_index。"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from tests.fixtures.build_archive import build_archive_html
from umagic.sources.base import RawPage
from umagic.sources.netkeiba import list_race_keys, parse_archive

FETCHED_AT = datetime(2026, 8, 16, tzinfo=timezone.utc)


def _page(body: bytes, race_id: int = 1, page_kind="archive") -> RawPage:
    return RawPage(source="netkeiba_jra", page_kind=page_kind, source_key=str(race_id),
                   url="https://db.netkeiba.com/race/x/", body=body, encoding="unknown",
                   fetched_at=FETCHED_AT, from_cache=False)


def _runner(**kw):
    base = dict(finish="1", frame=1, number=1, name="馬", passage="")
    base.update(kw)
    return base


# --- 1〜4: 着順欄 -----------------------------------------------------------

def test_1_demotion_marker():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="4(降)", passage="1-1-1-1")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["status"] == "降着"
    assert pr.runners[0]["finish_pos"] == 4


def test_2_dnf_marker():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="中", passage="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["status"] == "競走中止"
    assert pr.runners[0]["finish_pos"] is None


def test_3_scratched_marker():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="除", passage="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["status"] == "競走除外"
    assert pr.runners[0]["finish_pos"] is None


def test_4_unknown_marker_rejected():
    """`_STATUS_MAP` に無い表記は棄却され `rejected_rows` に落ちる。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="?", passage="")])
    pr = parse_archive(_page(html))
    assert len(pr.runners) == 0
    assert len(pr.rejected) == 1
    assert pr.rejected[0].reason == "unknown_finish_marker"


def test_4b_disqualification_marker():
    """D-034: 失格は `失` の1文字。10年分拡張取り込み（2015〜2021年）で
    実例を1件確認した（`202005050104`、`Q-023` を解決）。実際に走った馬
    （タイム・通過順を持つ）が失格になる形で、着差欄は空になる。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="失", passage="7-7-8")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["status"] == "失格"
    assert pr.runners[0]["finish_pos"] is None
    assert len(pr.rejected) == 0


def test_3b_scratched_marker():
    """D-048: 出走取消は `取` の1文字。P-0 の3年分取り込みで220件確認した。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="取", passage="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["status"] == "出走取消"
    assert pr.runners[0]["finish_pos"] is None
    assert len(pr.rejected) == 0


# --- 5〜6: 馬体重 ------------------------------------------------------------

def test_5_weight_unmeasured():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", horse_weight="計不")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["horse_weight"] is None
    assert pr.runners[0]["weight_diff"] is None


def test_6_weight_parsed():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", horse_weight="490(-2)")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["horse_weight"] == 490
    assert pr.runners[0]["weight_diff"] == -2


# --- 7〜8: タイム・単勝 ------------------------------------------------------

def test_7_time_parsed():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", time="1:08.0")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["time_sec"] == 68.0


def test_8_odds_dash_is_null():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", odds="---")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["odds_win"] is None


# --- 9〜10e: コーナー通過順 --------------------------------------------------

def test_9_straight_course_no_corners():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[], include_corner_table=True,
                              runners=[_runner(passage="13")])
    pr = parse_archive(_page(html))
    assert pr.race["corner_nos"] == []
    assert pr.runners[0]["corners"] == []  # 通過列の "13" は採らない


def test_10_empty_passage_is_null():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["corners"] is None


def test_10b_length_mismatch_row_kept_corners_null():
    """D-044: 要素数不一致は行を棄却せず corners=NULL として取り込む。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="3-2")])
    pr = parse_archive(_page(html))
    assert len(pr.runners) == 1
    assert pr.runners[0]["corners"] is None
    assert any(r.reason == "corners_length_mismatch" for r in pr.rejected)


def test_10c_two_corner_course():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[3, 4],
                              runners=[_runner(passage="3-2")])
    pr = parse_archive(_page(html))
    assert pr.race["corner_nos"] == [3, 4]
    assert pr.runners[0]["corners"] == [3, 2]


def test_10d_dnf_empty_passage_is_normal():
    """D-044: 完走しなかった馬の空 corners は正常。rejected_rows に乗らない。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(finish="中", passage="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["corners"] is None
    assert pr.runners[0]["status"] == "競走中止"
    assert len(pr.rejected) == 0


def test_10e_unparsable_corner_header():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=None, corner_row_labels=["謎コーナー"],
                              runners=[_runner(passage="1-1")])
    pr = parse_archive(_page(html))
    assert pr.race["corner_nos"] is None
    assert pr.runners[0]["corners"] is None
    assert any(r.reason == "corner_header_unparsed" for r in pr.rejected)


# --- 11: エンティティ同定は test_ids.py ------------------------------------
# --- 12: キャッシュヒットは test_cache.py -----------------------------------


# --- 直線競走・ダート・方向表記 ----------------------------------------------

@pytest.mark.parametrize("surface,direction,shape,distance,expect", [
    ("芝", "右", "", 2000, ("芝", "右", 2000)),
    ("芝", "左", "", 2400, ("芝", "左", 2400)),
    ("ダート", "右", "", 1800, ("ダート", "右", 1800)),
    ("芝", "直線", "", 1000, ("芝", "直線", 1000)),
    # 中山・新潟の外回り
    ("芝", "右", " 外", 1200, ("芝", "右", 1200)),
    # 阪神・京都の3200m は外回りから内回りへ入る。`外` か `内` の一方しか
    # 見ない正規表現では松籟S（202209010609）が読めず取り込みが落ちた
    ("芝", "右", " 外-内", 3200, ("芝", "右", 3200)),
    # 中山3600m は1周が短く2周する。「距離の直前は数字以外」という前提が
    # 周回数の "2" で破れ、ステイヤーズS（202206050111）が読めず落ちた
    ("芝", "右", " 内2周", 3600, ("芝", "右", 3600)),
])
def test_distance_notations(surface, direction, shape, distance, expect):
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              surface=surface, direction=direction,
                              course_shape=shape, distance=distance,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert (r["surface"], r["direction"], r["distance"]) == expect


def test_jump_race_distance_is_not_parsed():
    """D-025 / D-047: 障害は day_index で除外するが、すり抜けてもここで読めない。

    表記「障芝 ダート2910m」は `芝` も `ダ` も内側に含むため、部分一致では
    誤って拾ってしまう。読めてしまうと `surface='芝'` の平地レースとして
    静かに学習データへ混入する。
    """
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              surface="障害", direction="", course_shape="芝 ダート",
                              distance=2910, corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["distance"] is None
    assert r["surface"] is None


def test_dirt_and_direction_parsed():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              surface="ダート", direction="左", distance=1600,
                              corner_nos=[3, 4], runners=[_runner(passage="1-1")])
    pr = parse_archive(_page(html))
    assert pr.race["surface"] == "ダート"
    assert pr.race["direction"] == "左"
    assert pr.race["distance"] == 1600


def test_header_fields_and_headcounts():
    html = build_archive_html(
        race_id=999, date_y=2024, date_m=3, date_d=10, course="中山", race_number=5,
        surface="芝", direction="右", distance=1200, weather="曇", track_condition="稍重",
        post_time="14:35", corner_nos=[3, 4],
        runners=[_runner(finish="1", number=1, passage="1-1"),
                 _runner(finish="中", number=2, passage="")],
    )
    pr = parse_archive(_page(html, race_id=999))
    r = pr.race
    assert (r["date"].year, r["date"].month, r["date"].day) == (2024, 3, 10)
    assert r["course"] == "中山"
    assert r["race_number"] == 5
    assert r["weather"] == "曇"
    assert r["track_condition"] == "稍重"
    assert r["post_time"] == "14:35"
    assert r["n_entries"] == 2
    assert r["n_starters"] == 2  # 競走中止もゲートは出ている


def test_empty_template_detected_no_race_table():
    html = b"<html><body>no race data here</body></html>"
    pr = parse_archive(_page(html))
    assert pr.race["course"] is None
    assert pr.runners == []


# --- payouts / laps ---------------------------------------------------------

def test_payouts_combination_normal_form():
    html = build_archive_html(
        race_id=1, date_y=2023, date_m=1, date_d=1, corner_nos=[1, 2, 3, 4],
        runners=[_runner(passage="1-1-1-1")],
        payouts=[
            {"bet_type": "単勝", "combo": "5", "payout": 800, "popularity": 2},
            {"bet_type": "馬連", "combo": "9 - 5", "payout": 690, "popularity": 3},
            {"bet_type": "馬単", "combo": "5 → 9", "payout": 2330, "popularity": 6},
            {"bet_type": "三連複", "combo": "9 - 5 - 3", "payout": 4700, "popularity": 12},
            {"bet_type": "三連単", "combo": "5 → 9 → 3", "payout": 29810, "popularity": 79},
        ],
    )
    pr = parse_archive(_page(html))
    by_type = {p["bet_type"]: p for p in pr.payouts}
    assert by_type["馬連"]["combination"] == [5, 9]        # 昇順に正規化
    assert by_type["馬単"]["combination"] == [5, 9]        # 着順のまま
    assert by_type["三連複"]["combination"] == [3, 5, 9]   # 昇順
    assert by_type["三連単"]["combination"] == [5, 9, 3]   # 着順のまま
    assert by_type["馬連"]["comb_key"] == "5-9"


def test_payouts_ordered_types_accept_hyphen_form():
    """`D-206`: netkeibaの表記が矢印(→)からハイフン(-)に変わった実例を
    2026-09に確認した（9/5週の実データ、`ValueError: invalid literal
    for int() with base 10: '11-9'` として70レース全件が失敗した）。
    矢印が無い場合はハイフン区切りにフォールバックし、着順の並びは
    そのまま保つ（`_ASC_TYPES`のような`sorted`はしない）。
    """
    html = build_archive_html(
        race_id=1, date_y=2026, date_m=9, date_d=5, corner_nos=[1, 2, 3, 4],
        runners=[_runner(passage="1-1-1-1")],
        payouts=[
            {"bet_type": "馬単", "combo": "11-9", "payout": 1360, "popularity": 6},
            {"bet_type": "三連単", "combo": "11-9-5", "payout": 11370, "popularity": 79},
        ],
    )
    pr = parse_archive(_page(html))
    by_type = {p["bet_type"]: p for p in pr.payouts}
    assert by_type["馬単"]["combination"] == [11, 9]       # 着順のまま(sortedしない)
    assert by_type["三連単"]["combination"] == [11, 9, 5]  # 着順のまま


def test_laps_parsed_in_order():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4], runners=[_runner(passage="1-1-1-1")],
                              laps=[12.6, 10.7, 12.0, 12.6])
    pr = parse_archive(_page(html))
    assert [l["furlong_no"] for l in pr.laps] == [1, 2, 3, 4]
    assert [l["lap_sec"] for l in pr.laps] == [12.6, 10.7, 12.0, 12.6]


# --- day_index ---------------------------------------------------------------

def _day_index_entry(race_id: str, title: str, surface_text: str) -> str:
    return (
        f'<dl><dt>1R</dt><dd><a href="/race/{race_id}/" title="{title}">{title}</a>'
        f'<br/><div>{surface_text}<br/></div></dd></dl>'
    )


def test_list_race_keys_jra_only():
    body = (
        '<html><head><meta charset="utf-8"></head><body>'
        '<h3>中央</h3><div>'
        + _day_index_entry("202305021201", "3歳未勝利", "ダ1600m")
        + _day_index_entry("202308011201", "3歳未勝利", "芝1600m")
        + "</div>"
        + '<h3>地方</h3><div>'
        + _day_index_entry("202336052801", "C2", "ダ850m")
        + "</div></body></html>"
    ).encode("utf-8")
    keys = list_race_keys(_page(body, page_kind="day_index"))
    assert keys == ["202305021201", "202308011201"]


def test_list_race_keys_excludes_jump_races():
    """D-025: 障害レースはスコープ外。day_index の距離表記 "障..." で弾く。"""
    body = (
        '<html><head><meta charset="utf-8"></head><body>'
        '<h3>中央</h3><div>'
        + _day_index_entry("202305021204", "3歳未勝利", "芝1600m")
        + _day_index_entry("202308011204", "障害4歳以上未勝利", "障2910m")
        + "</div></body></html>"
    ).encode("utf-8")
    keys = list_race_keys(_page(body, page_kind="day_index"))
    assert keys == ["202305021204"]


def test_list_race_keys_no_central_section():
    body = "<html><body>no races today</body></html>".encode("utf-8")
    assert list_race_keys(_page(body, page_kind="day_index")) == []


# --- D-049: smalltxt / 所属 -------------------------------------------------

@pytest.mark.parametrize("cond,expect_class,expect_rule", [
    ("3歳オープン  (国際) 牡・牝(指)(定量)", "オープン", "定量"),
    ("4歳以上1勝クラス  (混)[指](ハンデ)", "1勝クラス", "ハンデ"),
    ("3歳未勝利  (混)[指](馬齢)", "未勝利", "馬齢"),
    ("2歳新馬  (混)(馬齢)", "新馬", "馬齢"),
    ("3歳以上2勝クラス  (混)(特指)(定量)", "2勝クラス", "定量"),
    ("4歳以上3勝クラス  (混)(ハンデ)", "3勝クラス", "ハンデ"),
    ("3歳以上オープン  (国際)(特指)(別定)", "オープン", "別定"),
    # 2026-09-05〜09-06の結果ページは条件部が旧称（全角数字）で出ていた（`D-212`）
    ("３歳以上 ５００万下  牝[指] (定量)", "1勝クラス", "定量"),
    ("３歳以上 １０００万下  (混)[指] (定量)", "2勝クラス", "定量"),
    ("４歳以上 １６００万下  (混)[指] (ハンデ)", "3勝クラス", "ハンデ"),
])
def test_3c_smalltxt_class_and_weight_rule(cond, expect_class, expect_rule):
    """年齢条件が前置されるため、部分一致でクラスを採る（D-049）。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4], smalltxt_cond=cond,
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["race_class"] == expect_class
    assert r["weight_rule"] == expect_rule


def test_3d_meeting_no_and_day():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              course="中山", meeting_no=2, meeting_day=12,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert (r["meeting_no"], r["meeting_day"]) == (2, 12)


def test_3e_affiliation_parsed():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", affiliation="[西]")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["affiliation"] == "西"


def test_affiliation_absent_is_null():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1", affiliation="")])
    pr = parse_archive(_page(html))
    assert pr.runners[0]["affiliation"] is None


def test_unknown_race_class_recorded_but_race_kept():
    """D-049: クラスが対応表に無くてもレースは取り込み、rejected_rows に残す。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              smalltxt_cond="3歳4勝クラス  (混)(定量)",
                              runners=[_runner(passage="1-1-1-1")])
    pr = parse_archive(_page(html))
    assert pr.race["race_class"] is None
    assert pr.race["weight_rule"] == "定量"      # 斤量条件は取れる
    assert len(pr.runners) == 1                   # 行は捨てない
    assert any(r.reason == "unknown_race_class" for r in pr.rejected)


# --- Q-047 段階②: NAR（大井）の会場名・クラス表記（D-176） -----------------

def test_nar_course_fallback_when_active_link_is_race_number():
    """`class=\"active\"` リンクがレース番号（\"7R\"）を拾うNAR実機の不具合
    パターンを、smalltxtの開催表記からの会場名で補う。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=5, date_d=22,
                              course="大井", active_link_text="7R",
                              smalltxt_cond="(別定)",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["course"] == "大井"


def test_jra_course_unaffected_when_active_link_looks_valid():
    """active リンクが会場名らしい値のときは、smalltxt と食い違っても
    active リンク側（一次情報源）を優先する——JRAの既存挙動を変えない。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=5, date_d=22,
                              course="東京", active_link_text="スギノコースA",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["course"] == "スギノコースA"


def test_grade_juusho_parsed():
    """「(重賞)」は地方限定重賞の見出し表記（JpnI〜IIIを持たない）。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=6, date_d=7,
                              course="大井", title="第69回東京ダービー競走(重賞)",
                              smalltxt_cond="(別定)",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["grade"] == "重賞"
    assert r["race_class"] is None   # 重賞は級別を持たない（JRAのG1と同じ扱い）


@pytest.mark.parametrize("title,expect_class", [
    ("ヘルメス賞(C1)", "C1"),
    ("南風賞競走(B1B2)", "B1B2"),
    ("カイピリーニャ賞(C2三)", "C2"),           # 括弧内の組番号は無視してクラスだけ採る
    ("C3五　六", "C3"),                      # 括弧無し・見出し先頭のクラス表記
    ("2歳　新馬", "新馬"),
    ("ゆりかもめオープン競(4上)", "オープン"),
])
def test_nar_race_class_parsed_for_oi(title, expect_class):
    html = build_archive_html(race_id=1, date_y=2023, date_m=5, date_d=1,
                              course="大井", title=title, smalltxt_cond="(別定)",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["race_class"] == expect_class


def test_nar_race_class_unparsed_for_prize_bracket_race():
    """収得賞金帯レース（クラス文字を持たない）は素直に未解析のまま扱う——
    生の賞金帯テキストを race_class に流用すると年ごとに実質ユニークな値に
    なり F-304 の class_key を汚すため、あえて拾わない設計（`D-176`）。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=5, date_d=1,
                              course="大井", title="3歳　164万",
                              smalltxt_cond="93万円以上164万円未満 (別定)",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    pr = parse_archive(_page(html))
    assert pr.race["race_class"] is None
    assert any(r.reason == "unknown_race_class" for r in pr.rejected)


def test_nar_race_class_parsing_scoped_to_oi_only():
    """`course` が大井以外なら、見出しがNAR風でもNAR用の解析を試みない
    （段階②はまだ大井以外の見出し書式を検証していないため）。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=5, date_d=1,
                              course="東京", title="ヘルメス賞(C1)",
                              smalltxt_cond="(別定)",
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).race
    assert r["race_class"] is None


def _nar_hold_block(course_name: str, race_ids: list[str]) -> str:
    links = "".join(f'<a href="/race/{rid}/">{rid}</a>' for rid in race_ids)
    return f'<dt class="race_top_hold_data"><p>{course_name}</p></dt><dd>{links}</dd>'


def test_list_nar_race_keys_filters_by_course():
    from umagic.sources.netkeiba import list_nar_race_keys

    body = (
        '<html><head><meta charset="utf-8"></head><body>'
        '<h3>中央</h3><div>'
        + _day_index_entry("202305021201", "3歳未勝利", "ダ1600m")
        + "</div>"
        '<h3>地方</h3>'
        + _nar_hold_block("大井", ["202344052207", "202344052211"])
        + _nar_hold_block("川崎", ["202345052301"])
        + "</body></html>"
    ).encode("utf-8")
    keys = list_nar_race_keys(_page(body, page_kind="day_index"), "大井")
    assert keys == ["202344052207", "202344052211"]


def test_list_nar_race_keys_no_local_section():
    from umagic.sources.netkeiba import list_nar_race_keys

    body = "<html><body>no races today</body></html>".encode("utf-8")
    assert list_nar_race_keys(_page(body, page_kind="day_index"), "大井") == []


# --- D-050: 血統 -------------------------------------------------------------

def _ped_html(pairs):
    """(rowspan, horse_key) の並びから血統表を組み立てる。"""
    cells = "".join(
        f'<td rowspan="{rs}" class="b_ml"><a href="https://db.netkeiba.com/horse/{k}/">馬{k}</a></td>'
        for rs, k in pairs
    )
    return ('<html><head><meta charset="utf-8"></head><body>'
            f'<table class="blood_table detail"><tr>{cells}</tr></table>'
            "</body></html>").encode("utf-8")


def _ped_page(body, key="2020103532"):
    return RawPage(source="netkeiba_jra", page_kind="horse_ped", source_key=key,
                   url="x", body=body, encoding="unknown",
                   fetched_at=FETCHED_AT, from_cache=False)


def test_pedigree_extracts_sire_dam_damsire():
    """1つ目の rowspan=16 が父、2つ目が母、母の後の最初の rowspan=8 が母父。"""
    from umagic.sources.netkeiba import parse_pedigree
    body = _ped_html([
        (16, "SIRE"), (8, "SIRE_S"), (4, "x1"), (2, "x2"),   # 父系
        (16, "DAM"), (8, "DAMSIRE"), (4, "y1"), (2, "y2"),   # 母系
    ])
    ped = parse_pedigree(_ped_page(body))
    assert ped["sire_key"] == "SIRE"
    assert ped["dam_key"] == "DAM"
    assert ped["damsire_key"] == "DAMSIRE"


def test_pedigree_damsire_taken_after_dam_not_before():
    """父側にも rowspan=8 があるため、母より前のものを拾ってはならない。"""
    from umagic.sources.netkeiba import parse_pedigree
    body = _ped_html([(16, "SIRE"), (8, "父の父"), (16, "DAM"), (8, "母の父")])
    ped = parse_pedigree(_ped_page(body))
    assert ped["damsire_key"] == "母の父"


def test_pedigree_missing_table_returns_nulls():
    """D-050: 解釈できなければ推測で補わず None を返す。"""
    from umagic.sources.netkeiba import parse_pedigree
    body = b'<html><head><meta charset="utf-8"></head><body>no pedigree</body></html>'
    ped = parse_pedigree(_ped_page(body))
    assert ped["sire_key"] is None and ped["dam_key"] is None and ped["damsire_key"] is None


def test_pedigree_foreign_ancestor_key():
    """外国産の先祖は 000a001fb6 のような非数値キーを持つ。"""
    from umagic.sources.netkeiba import parse_pedigree
    body = _ped_html([(16, "2012104668"), (8, "000a001fb6"), (16, "2014106097"), (8, "1998101554")])
    ped = parse_pedigree(_ped_page(body))
    assert ped["sire_key"] == "2012104668"
    assert ped["damsire_key"] == "1998101554"


# --- D-057: 騎手名・調教師名 ------------------------------------------------

def test_jockey_and_trainer_names_parsed():
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1")])
    r = parse_archive(_page(html)).runners[0]
    assert r["jockey_name"] == "00000"      # fixture はキーを表示名にしている
    assert r["trainer_name"] == "00000"
    assert r["jockey_source_key"] == "00000"


# --- D-165: 馬主 -------------------------------------------------------------

def test_owner_source_key_and_name_parsed():
    """`馬主` 欄は `/owner/result/recent/{id}/` へのリンク（`D-165`）。"""
    html = build_archive_html(race_id=1, date_y=2023, date_m=1, date_d=1,
                              corner_nos=[1, 2, 3, 4],
                              runners=[_runner(passage="1-1-1-1",
                                               owner_key="180800",
                                               owner_name="東京ホースレーシング")])
    r = parse_archive(_page(html)).runners[0]
    assert r["owner_source_key"] == "180800"
    assert r["owner_name"] == "東京ホースレーシング"


def test_owner_id_link_pattern_recognized():
    """`_parse_id_link` は騎手・調教師と同じ `owner/result/recent/{id}/` 形式を認識する。"""
    from umagic.sources.netkeiba import _parse_id_link
    cell = '<a href="/owner/result/recent/180800/" title="東京ホースレーシング">東京ホースレーシング</a>'
    assert _parse_id_link(cell) == "180800"


def test_id_link_recognized_with_absolute_url():
    """2026-09-05以降の結果ページは絶対リンク。相対と同じIDを取る（`D-212`）。

    旧パターンは先頭が `/` のリンクしか受け付けず、9/5以降の全出走行で馬・騎手・
    調教師・馬主のIDが取れなかった（馬は `name:` の代用キーに落ちた）。
    """
    from umagic.sources.netkeiba import _parse_id_link, _parse_link_name
    base = "https://db.netkeiba.com"
    cases = [
        (f'<a href="{base}/horse/2024107165/" title="ジーティーマイカ">ジーティーマイカ</a>', "2024107165"),
        (f'<a href="{base}/jockey/result/recent/01126/" title="北村友">北村友</a>', "01126"),
        (f'[東]<a href="{base}/trainer/result/recent/01210/" title="堀宣行">堀宣行</a>', "01210"),
        (f'<a href="{base}/owner/result/recent/180800/" title="東京ホースレーシング">東京ホースレーシング</a>', "180800"),
        # 相対リンク（2025年以前）も従来どおり
        ('<a href="/horse/2022110081/" title="テーオーエルビス">テーオーエルビス</a>', "2022110081"),
    ]
    for cell, expected in cases:
        assert _parse_id_link(cell) == expected, cell
    # 絶対リンクでもIDが空（海外調教馬など）なら None（`D-206` の空ID対応を保つ）
    assert _parse_id_link(f'<a href="{base}/horse/" title="ファストネットワーク">ファストネットワーク</a>') is None
    # 名前の取得はリンクの形に依存しない
    assert _parse_link_name(cases[2][0]) == "堀宣行"


def test_trainer_name_excludes_affiliation_marker():
    """調教師欄は先頭に [東] 等が付く。名前に混ぜない（D-057）。"""
    from umagic.sources.netkeiba import _parse_link_name
    cell = '[西]<a href="/trainer/result/recent/01070/" title="堀宣行">堀宣行</a>'
    assert _parse_link_name(cell) == "堀宣行"


def test_link_name_absent_is_null():
    from umagic.sources.netkeiba import _parse_link_name
    assert _parse_link_name("[東]") is None


def test_list_race_keys_bypasses_cache_for_recent_dates():
    """`D-204`: `NetkeibaJraSource.list_race_keys`は、対象日が
    直近（`_DAY_INDEX_RECENT_DAYS`日以内）なら`bypass_cache=True`で
    `fetcher.get()`を呼ぶ。過去の確定済み日は`False`のまま
    （毎回全履歴を再取得しないため）。"""
    from datetime import date, timedelta

    from umagic.sources.netkeiba import NetkeibaJraSource

    calls = []

    class _RecordingFetcher:
        def get(self, url, *, source, page_kind, source_key, bypass_cache=False):
            calls.append(bypass_cache)
            from umagic.sources.base import RawPage
            from datetime import datetime, timezone
            return RawPage(source=source, page_kind=page_kind, source_key=source_key,
                           url=url, body=b"<html></html>", encoding="unknown",
                           fetched_at=datetime.now(timezone.utc), from_cache=False)

    src = NetkeibaJraSource(_RecordingFetcher())
    src.list_race_keys(date.today())  # 今日
    src.list_race_keys(date.today() - timedelta(days=1))  # 直近
    src.list_race_keys(date.today() - timedelta(days=30))  # 過去

    assert calls == [True, True, False]
