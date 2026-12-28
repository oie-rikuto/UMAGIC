"""`D-195` 予想の記録・採点のテスト。

発走前記録の強制（結果確定済みレースの拒否）と、`D-008` の規律
（信頼区間つきの回収率）が守られることを確認する。
"""

import json
from datetime import datetime

import duckdb
import pytest

from umagic.prediction_log import (
    Pick,
    PredictionRecord,
    append_prediction,
    list_predictions,
    now_iso,
    post_at_iso,
    score_predictions,
)


def _record(race_id: int = 202699010101, agent: str = "selector-v1", **kw) -> PredictionRecord:
    return PredictionRecord(
        race_id=race_id, race_date="2026-09-06", logged_at=now_iso(), agent=agent,
        picks=kw.pop("picks", [Pick(bet_type="複勝", horse_numbers=[3])]), **kw,
    )


@pytest.fixture
def settled_conn():
    """1レースだけ結果が確定しているDB。払戻は複勝3番=180円、ワイド3-5番=420円。"""
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE runners (race_id BIGINT, number SMALLINT, finish_pos SMALLINT, "
                 "popularity SMALLINT, status VARCHAR DEFAULT '出走')")
    conn.execute("CREATE TABLE payouts (race_id BIGINT, bet_type VARCHAR, "
                 "combination SMALLINT[], payout BIGINT)")
    conn.execute("INSERT INTO runners (race_id, number, finish_pos, popularity) VALUES "
                 "(1, 3, 1, 2), (1, 5, 2, 1), (1, 7, 8, 3)")
    conn.execute("INSERT INTO payouts VALUES "
                 "(1, '複勝', [3], 180), (1, 'ワイド', [3, 5], 420), (1, '単勝', [3], 320)")
    return conn


def test_append_and_score_roundtrip(settled_conn, tmp_path):
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1, picks=[
        Pick(bet_type="複勝", horse_numbers=[3]),
        Pick(bet_type="ワイド", horse_numbers=[3, 5]),
        Pick(bet_type="複勝", horse_numbers=[7]),  # 不的中
    ]), log_path=log)

    out = score_predictions(settled_conn, log_path=log)
    assert out["n_races_logged"] == 1
    assert out["n_races_settled"] == 1
    # 複勝: 1.8 + 0.0 = 1.8 / 2点 = 0.9
    assert out["by_bet_type"]["複勝"]["roi"] == pytest.approx(0.9)
    assert out["by_bet_type"]["複勝"]["hit_rate"] == pytest.approx(0.5)
    assert out["by_bet_type"]["ワイド"]["roi"] == pytest.approx(4.2)
    # 全体: (1.8 + 4.2 + 0.0) / 3 = 2.0
    assert out["overall"]["roi"] == pytest.approx(2.0)
    assert len(out["overall"]["ci95"]) == 2
    assert out["overall"]["ci95"][0] <= out["overall"]["roi"] <= out["overall"]["ci95"][1]


def test_append_rejects_race_with_known_result(settled_conn, tmp_path):
    """発走前記録の強制。結果を見てから書いた予想は検証に使えない。"""
    with pytest.raises(ValueError, match="既に結果が確定"):
        append_prediction(_record(race_id=1), log_path=tmp_path / "log.jsonl",
                          conn=settled_conn)


def test_append_rejects_duplicate_race_and_agent(tmp_path):
    """同じレース・同じエージェントでの後出し差し替えを拒否する。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1), log_path=log)
    with pytest.raises(ValueError, match="既にあります"):
        append_prediction(_record(race_id=1), log_path=log)
    # 別エージェントなら同じレースに記録できる（構成比較のため）
    append_prediction(_record(race_id=1, agent="analyst-v1"), log_path=log)
    assert len(list_predictions(log_path=log)) == 2


def test_pick_validation_rejects_unsupported_bet_types():
    """`D-008`: 3連単等は検出力が無いため記録対象外。"""
    with pytest.raises(ValueError, match="対象外"):
        Pick(bet_type="三連単", horse_numbers=[1, 2, 3]).validate()
    with pytest.raises(ValueError, match="2頭"):
        Pick(bet_type="ワイド", horse_numbers=[1]).validate()
    with pytest.raises(ValueError, match="1頭"):
        Pick(bet_type="複勝", horse_numbers=[1, 2]).validate()
    with pytest.raises(ValueError, match="stake"):
        Pick(bet_type="複勝", horse_numbers=[1], stake=0).validate()


def test_score_excludes_unsettled_races(settled_conn, tmp_path):
    """結果が未確定のレースは採点から除く（記録には残る）。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1), log_path=log)
    append_prediction(_record(race_id=999), log_path=log)  # 結果なし
    out = score_predictions(settled_conn, log_path=log)
    assert out["n_races_logged"] == 2
    assert out["n_races_settled"] == 1
    assert out["overall"]["n_bets"] == 1


def test_score_on_empty_log_is_safe(settled_conn, tmp_path):
    out = score_predictions(settled_conn, log_path=tmp_path / "nothing.jsonl")
    assert out["n_races_logged"] == 0
    assert out["overall"] is None


def test_weight_confirmed_defaults_to_none_and_round_trips(tmp_path):
    """`D-203`: 明示しなければ`None`（未確認）のまま記録・一覧に残る。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1), log_path=log)
    df = list_predictions(log_path=log)
    assert df["weight_confirmed"][0] is None


def test_weight_confirmed_false_is_preserved_and_surfaced_in_score(settled_conn, tmp_path):
    """`D-203`: 馬体重未発表のまま記録された件数が`score_predictions`の
    `warning`に出る（運用ランブック1.2節違反の検知）。"""
    log = tmp_path / "log.jsonl"
    rec = PredictionRecord(
        race_id=1, race_date="2026-09-05", logged_at=now_iso(), agent="selector-v1",
        picks=[Pick(bet_type="複勝", horse_numbers=[3])], weight_confirmed=False,
    )
    append_prediction(rec, log_path=log)

    df = list_predictions(log_path=log)
    assert df["weight_confirmed"][0] is False

    out = score_predictions(settled_conn, log_path=log)
    assert "warning" in out
    assert "1件" in out["warning"]


def test_weight_confirmed_true_produces_no_warning(settled_conn, tmp_path):
    log = tmp_path / "log.jsonl"
    rec = PredictionRecord(
        race_id=1, race_date="2026-09-05", logged_at=now_iso(), agent="selector-v1",
        picks=[Pick(bet_type="複勝", horse_numbers=[3])], weight_confirmed=True,
    )
    append_prediction(rec, log_path=log)
    out = score_predictions(settled_conn, log_path=log)
    assert "warning" not in out


# --- D-214: 記録時点のオッズと履歴の健全性 ---------------------------------------

def test_market_snapshot_and_data_health_are_stored_and_do_not_break_listing(settled_conn, tmp_path):
    """渡した `market_snapshot` と `data_health` はそのまま記録に残り、一覧・採点を壊さない。"""
    log = tmp_path / "log.jsonl"
    snap = {"fetched_at": "2026-12-27T14:40:00+09:00", "horses": [{"number": 3, "win_odds": 4.0}]}
    health = {"db_stale": False, "zero_history_numbers": []}
    rec = PredictionRecord(
        race_id=1, race_date="2026-09-05", logged_at=now_iso(), agent="selector-v1",
        picks=[Pick(bet_type="複勝", horse_numbers=[3])], market_snapshot=snap, data_health=health,
    )
    append_prediction(rec, log_path=log)
    stored = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert stored["market_snapshot"] == snap and stored["data_health"] == health
    # 旧記録（2項目が無い行）と混ざっていても、一覧と採点が動く
    append_prediction(_record(race_id=2), log_path=log)
    assert list_predictions(log_path=log).height == 2
    assert score_predictions(settled_conn, log_path=log)["n_races_logged"] == 2


def test_record_without_new_fields_keeps_the_old_json_shape():
    d = json.loads(_record().to_json())
    assert "market_snapshot" not in d and "data_health" not in d and "track_measure" not in d


def test_track_measure_is_stored_when_given(tmp_path):
    """記録した時点の含水率・クッション値（`D-215`）が、そのまま残る。"""
    log = tmp_path / "log.jsonl"
    tm = {"course": "中山", "target_day": {"date": "2026-12-27", "cushion": {"value": 9.4, "label": "標準"}}}
    rec = PredictionRecord(
        race_id=1, race_date="2026-09-05", logged_at=now_iso(), agent="selector-v1",
        picks=[Pick(bet_type="複勝", horse_numbers=[3])], track_measure=tm,
    )
    append_prediction(rec, log_path=log)
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["track_measure"] == tm


# --- D-217: 機械的な買い方との比較 -------------------------------------------------

def test_baseline_uses_final_popularity_for_old_records(settled_conn, tmp_path):
    """`market_snapshot` の無い旧記録は確定人気で比べ、比の規則は出さない。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1, picks=[
        Pick(bet_type="複勝", horse_numbers=[3], stake=10.0)]), log_path=log)
    out = score_predictions(settled_conn, log_path=log)["vs_baselines"]
    assert list(out) == ["1〜3番人気の複勝"]
    row = out["1〜3番人気の複勝"]
    assert row["agent"]["roi"] == pytest.approx(1.8)
    assert row["baseline"]["roi"] == pytest.approx(0.6)  # 3頭に均等、的中は3番の1.8倍だけ
    assert row["diff"]["roi"] == pytest.approx(1.2)


def test_baseline_ratio_rule_uses_snapshot_and_skips_scratched(settled_conn, tmp_path):
    """比の規則は記録時点の値で選ぶ。モデル確率3%未満と、記録後に取り消した馬は選ばない。"""
    log = tmp_path / "log.jsonl"
    settled_conn.execute("INSERT INTO runners VALUES (1, 9, NULL, NULL, '出走取消')")
    snap = {"horses": [
        {"number": 3, "popularity": 1, "model_prob": 0.20, "ratio": 1.5},
        {"number": 5, "popularity": 2, "model_prob": 0.02, "ratio": 9.0},
        {"number": 9, "popularity": 3, "model_prob": 0.30, "ratio": 5.0},  # 記録後に取消
    ]}
    append_prediction(_record(race_id=1, picks=[Pick(bet_type="複勝", horse_numbers=[7])],
                              market_snapshot=snap), log_path=log)
    out = score_predictions(settled_conn, log_path=log)["vs_baselines"]
    assert out["比の上位3頭の複勝（モデル確率3%以上）"]["baseline"]["roi"] == pytest.approx(1.8)
    assert out["1〜3番人気の複勝"]["baseline"]["roi"] == pytest.approx(0.9)


# --- D-218: selector-v2 の固定ルール -------------------------------------------------

def _v2_snapshot() -> dict:
    """A の候補は 3・5・7（6番人気の9番はモデル1位でも入らない）。"""
    return {"horses": [
        {"number": 3, "popularity": 1, "model_prob": 0.20, "ratio": 0.8},
        {"number": 5, "popularity": 2, "model_prob": 0.15, "ratio": 0.9},
        {"number": 7, "popularity": 5, "model_prob": 0.10, "ratio": 1.4},
        {"number": 8, "popularity": 4, "model_prob": 0.05, "ratio": 0.5},
        {"number": 9, "popularity": 6, "model_prob": 0.30, "ratio": 3.0},
    ]}


def _v2(picks, race_id=1, **kw) -> PredictionRecord:
    return _record(race_id=race_id, agent="selector-v2", picks=picks,
                   post_at=kw.pop("post_at", "2099-01-01T15:40:00+09:00"),
                   market_snapshot=kw.pop("market_snapshot", _v2_snapshot()), **kw)


def test_v2_accepts_candidates_bought_or_excluded(settled_conn, tmp_path):
    log = tmp_path / "log.jsonl"
    append_prediction(_v2(
        [Pick("複勝", [3], 6.0), Pick("ワイド", [3, 5], 4.0)],
        excluded=[{"number": 7, "reason": "馬体重", "note": "-18kg"}]), log_path=log)
    stored = json.loads(log.read_text(encoding="utf-8"))
    assert stored["excluded"][0]["reason"] == "馬体重"
    out = score_predictions(settled_conn, log_path=log)["vs_baselines"]
    # 外さずに3頭を均等に買った場合。的中は3番の1.8倍だけ
    assert out["5番人気以内でモデル上位3頭の複勝"]["baseline"]["roi"] == pytest.approx(0.6)


@pytest.mark.parametrize("picks, kw, match", [
    ([Pick("複勝", [3]), Pick("複勝", [5]), Pick("複勝", [9])], {}, "候補馬"),        # 候補外を買う
    ([Pick("複勝", [3]), Pick("複勝", [5])], {}, "候補馬"),                           # 7番を黙って外す
    ([Pick("複勝", [3]), Pick("複勝", [5])], {"excluded": [{"number": 7, "reason": "勘"}]}, "reason"),
    ([Pick("複勝", [3])], {"skip_reason": "DBが古い"}, "同時に"),
    ([Pick("複勝", [3])], {"market_snapshot": None}, "market_snapshot"),
    ([], {}, "候補馬"),
])
def test_v2_rejects_records_that_break_the_rule(tmp_path, picks, kw, match):
    with pytest.raises(ValueError, match=match):
        append_prediction(_v2(picks, **kw), log_path=tmp_path / "log.jsonl")


def test_v2_skip_is_logged_and_not_scored(settled_conn, tmp_path):
    log = tmp_path / "log.jsonl"
    append_prediction(_v2([], skip_reason="DBが古い", market_snapshot=None), log_path=log)
    out = score_predictions(settled_conn, log_path=log)
    assert out["n_races_skipped"] == 1
    assert out["overall"] is None and out["vs_baselines"] == {}


def test_excluded_and_skip_are_only_for_v2(tmp_path):
    with pytest.raises(ValueError, match="selector-v2"):
        append_prediction(_record(race_id=1, skip_reason="DBが古い"), log_path=tmp_path / "log.jsonl")


# --- D-219: 発走後の拒否・返還・外した判断の集計 -------------------------------------

def test_append_rejects_after_post_time(tmp_path):
    """結果の取り込みは数日遅れるので、発走時刻そのもので拒否する。"""
    log = tmp_path / "log.jsonl"
    post_at = post_at_iso({"date": "2026-12-27", "post_time": "15:40"})
    with pytest.raises(ValueError, match="発走時刻"):
        append_prediction(_record(post_at=post_at), log_path=log,
                          now=datetime.fromisoformat("2026-12-27T06:40:00+00:00"))
    append_prediction(_record(post_at=post_at), log_path=log,
                      now=datetime.fromisoformat("2026-12-27T06:39:00+00:00"))
    assert json.loads(log.read_text(encoding="utf-8"))["post_at"] == "2026-12-27T15:40:00+09:00"


def test_v2_requires_post_time(tmp_path):
    assert post_at_iso({"date": "2026-12-27", "post_time": None}) is None
    with pytest.raises(ValueError, match="post_at"):
        append_prediction(_v2([Pick("複勝", [3]), Pick("ワイド", [5, 7])], post_at=None),
                          log_path=tmp_path / "log.jsonl")


@pytest.mark.parametrize("status, refunded", [("出走取消", True), ("競走除外", True), ("競走中止", False)])
def test_scratched_horse_is_refunded_not_lost(settled_conn, tmp_path, status, refunded):
    log = tmp_path / "log.jsonl"
    settled_conn.execute("INSERT INTO runners VALUES (1, 9, NULL, NULL, ?)", [status])
    append_prediction(_record(race_id=1, picks=[
        Pick("複勝", [3]), Pick("複勝", [9]), Pick("ワイド", [3, 9])]), log_path=log)
    out = score_predictions(settled_conn, log_path=log)
    assert out.get("n_bets_refunded", 0) == (2 if refunded else 0)
    assert out["overall"]["roi"] == pytest.approx(1.8 if refunded else 0.6)
    assert out["vs_baselines"]["1〜3番人気の複勝"]["agent"]["roi"] == out["overall"]["roi"]


def test_all_refunded_race_has_no_roi(settled_conn, tmp_path):
    log = tmp_path / "log.jsonl"
    settled_conn.execute("INSERT INTO runners VALUES (1, 9, NULL, NULL, '競走除外')")
    append_prediction(_record(race_id=1, picks=[Pick("複勝", [9])]), log_path=log)
    out = score_predictions(settled_conn, log_path=log)
    assert out["overall"] is None and out["vs_baselines"] == {} and out["n_bets_refunded"] == 1


def test_exclusions_compare_excluded_and_kept_candidates(settled_conn, tmp_path):
    """候補 3・5・7 のうち、的中した3番を外し、5・7番を残した場合。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_v2([Pick("ワイド", [5, 7])], excluded=[{"number": 3, "reason": "騎手"}]),
                      log_path=log)
    out = score_predictions(settled_conn, log_path=log)["exclusions"]
    assert out["excluded"]["n_horses"] == 1 and out["excluded"]["roi"] == pytest.approx(1.8)
    assert out["kept"]["n_horses"] == 2 and out["kept"]["roi"] == 0
    assert out["by_reason"] == {"騎手": {"n_horses": 1, "n_in_money": 1, "roi": 1.8}}


def test_overall_interval_resamples_races_not_bets(settled_conn, tmp_path):
    """1レースしか無ければ、何点買っていても区間は1点に潰れる（`D-078`）。"""
    log = tmp_path / "log.jsonl"
    append_prediction(_record(race_id=1, picks=[Pick("複勝", [3]), Pick("複勝", [7])]), log_path=log)
    out = score_predictions(settled_conn, log_path=log)["overall"]
    assert out["ci95"] == [out["roi"], out["roi"]] and out["n_races"] == 1


def test_model_version_is_stored(tmp_path):
    log = tmp_path / "log.jsonl"
    append_prediction(_record(model_version={"trained_through": "2026-12-27"}), log_path=log)
    assert json.loads(log.read_text(encoding="utf-8"))["model_version"]["trained_through"] == "2026-12-27"
