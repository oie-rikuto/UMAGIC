"""`market_snapshot`（`D-214`）: Yahoo!スポーツ競馬のオッズページの解析と、市場確率・比。"""

from __future__ import annotations

from datetime import datetime

import pytest

from umagic.market_snapshot import (
    JST,
    build_snapshot,
    market_probs,
    odds_url,
    parse_pair_odds,
    parse_win_place,
    yahoo_id,
)

TFW = (
    "<table><tr><th>人気</th><th>枠番</th><th>馬番</th><th>馬名</th><th>単勝</th><th>複勝</th></tr>"
    "<tr><td>1</td><td>1</td><td>1</td><td>ジーティーマイカ</td><td>2.7</td><td>1.3 - 1.7</td></tr>"
    "<tr><td>2</td><td>5</td><td>9</td><td>プルヴィナル</td><td>3.2</td><td>1.3 - 1.6</td></tr>"
    "<tr><td>3</td><td>3</td><td>5</td><td>シルバーウィル</td><td>17.0</td><td>3.1 - 4.4</td></tr>"
    "<tr><td>-</td><td>2</td><td>3</td><td>取消馬</td><td>---</td><td>---</td></tr></table>"
    "<table><tr><th>人気</th><th>枠番</th><th>オッズ</th></tr><tr><td>1</td><td>1 - 5</td><td>4.6</td></tr></table>"
)
WIDE = (
    "<table><tr><th>人気</th><th>馬番</th><th>オッズ</th></tr>"
    "<tr><td>1</td><td>1 - 9</td><td>2.5 - 2.7</td></tr><tr><td>2</td><td>1 - 5</td><td>10.2 - 11.0</td></tr></table>"
    "<table><tr><th>人気</th><th>馬番</th><th>オッズ</th></tr>"
    "<tr><td>21</td><td>5 - 9</td><td>20.9 - 23.8</td></tr></table>"
)


def test_yahoo_id_drops_leading_20():
    assert yahoo_id("202609050411") == "2609050411"
    assert odds_url("202609050411", "tfw").endswith("/tfw/2609050411?ninki=1")
    with pytest.raises(ValueError):
        yahoo_id("2609050411")


def test_parse_win_place_reads_ranges():
    hs = parse_win_place(TFW)
    assert [h["number"] for h in hs] == [1, 9, 5, 3]  # 取消（馬番3、オッズ---）も行としては残る
    by = {h["number"]: h for h in hs}
    assert by[1]["win_odds"] == 2.7 and (by[1]["place_low"], by[1]["place_high"]) == (1.3, 1.7)
    assert by[1]["popularity"] == 1


def test_parse_win_place_keeps_scratched_horse_without_odds():
    hs = parse_win_place(TFW.replace("<td>3</td><td>取消馬", "<td>4</td><td>取消馬"))
    gone = [h for h in hs if h["horse_name"] == "取消馬"]
    assert gone and gone[0]["win_odds"] is None and gone[0]["place_low"] is None


def test_parse_pair_odds_collects_all_tables():
    ps = parse_pair_odds(WIDE)
    assert [p["pair"] for p in ps] == [[1, 9], [1, 5], [5, 9]]
    assert (ps[0]["odds_low"], ps[0]["odds_high"]) == (2.5, 2.7)


def test_market_probs_sum_to_one():
    mk = market_probs({1: 2.0, 2: 4.0, 3: 4.0})
    assert abs(sum(mk.values()) - 1) < 1e-9 and mk[1] == pytest.approx(0.5)


def test_build_snapshot_has_timestamp_ratio_and_wide():
    snap = build_snapshot(
        202609050411, TFW, WIDE, model_probs={1: 0.16, 9: 0.127, 5: 0.062},
        now=datetime(2026, 12, 13, 14, 40, tzinfo=JST),
    )
    assert snap["fetched_at"] == "2026-12-13T14:40:00+09:00" and snap["race_id"] == 202609050411
    h = {x["number"]: x for x in snap["horses"]}
    assert h[1]["ratio"] == pytest.approx(0.16 / h[1]["market_prob"], rel=1e-2)
    assert sum(x["market_prob"] for x in snap["horses"] if x["market_prob"]) == pytest.approx(1, abs=1e-2)
    assert h[3]["market_prob"] is None  # 取消馬は市場確率なし
    assert len(snap["wide"]) == 3
    assert snap["candidates"] == {"A": [1, 9, 5], "B": [5, 1, 9]}  # `D-218`
