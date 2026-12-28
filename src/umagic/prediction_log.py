"""エージェントの予想を発走前に記録し、結果確定後に採点する（`D-195`）。

`docs/mcp-server.md` は「この手順に従った予想が市場を上回るかは未検証。
検証するには予想を一定数溜めて回収率を見る以外に方法が無く、現時点では
その蓄積が無い」と書いていた。**その蓄積を作るための仕組み**である。

**記録は発走前でなければ意味がない。** 結果を見た後に「こう買っていれば」
と書けるなら検証にならない（`D-187` が in-sample 予測で示したのと同じ
罠）。`append_prediction()` は、発走時刻を過ぎた記録（`D-219`）と、対象レースの
結果が本番DBに既に存在する場合を拒否する（`inference.build_overlay()` の
`D-184` ガードと同じ考え方）。

採点は `D-008` の規律に従う——回収率には必ずブートストラップ信頼区間を
添え、少数の結果から結論を出さない。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import polars as pl

from umagic.market_snapshot import rule_candidates

BetType = Literal["単勝", "複勝", "ワイド"]

# `D-008`: 主評価券種は分散の小さい複勝・ワイド。3連単は控除率27.5%かつ
# 超高分散で検出力が無いため、記録の対象にしない
ALLOWED_BET_TYPES: frozenset[str] = frozenset({"単勝", "複勝", "ワイド"})

DEFAULT_LOG_PATH = Path("data/predictions_log.jsonl")

JST = timezone(timedelta(hours=9))

# 馬券が返還になる馬の状態（`D-219`）。競走中止・失格は返還されず、不的中になる
REFUND_STATUSES: frozenset[str] = frozenset({"出走取消", "競走除外"})

# 記録と同じレースを機械的に買った場合の比較対象（`D-217`）
BASELINE_FAVORITES = "1〜3番人気の複勝"
BASELINE_RATIO = "比の上位3頭の複勝（モデル確率3%以上）"
BASELINE_RULE_A = "5番人気以内でモデル上位3頭の複勝"

# `selector-v2`（`D-218`）は候補馬を固定ルールで決め、エージェントは外す判断だけをする。
# 理由を固定の区分で残させ、外した判断が得だったかを後から集計できるようにする
RULE_AGENT = "selector-v2"
EXCLUDE_REASONS: frozenset[str] = frozenset(
    {"馬体重", "枠・コース", "騎手", "調教・陣営", "馬場", "データ不備"})
SKIP_REASONS: frozenset[str] = frozenset({"候補をすべて除外", "DBが古い", "オッズ取得不可"})


@dataclass(frozen=True)
class Pick:
    """1点の買い目。`horse_numbers` は馬番（ワイドは2頭）。"""

    bet_type: str
    horse_numbers: list[int]
    stake: float = 1.0  # 単位を固定した相対値。金額ではない
    note: str = ""

    def validate(self) -> None:
        if self.bet_type not in ALLOWED_BET_TYPES:
            raise ValueError(
                f"bet_type={self.bet_type!r} は対象外です。"
                f"{sorted(ALLOWED_BET_TYPES)} のいずれかを使ってください"
                "（3連単等は D-008 により検出力が無く記録しません）"
            )
        n_expected = 2 if self.bet_type == "ワイド" else 1
        if len(self.horse_numbers) != n_expected:
            raise ValueError(
                f"{self.bet_type} の horse_numbers は{n_expected}頭です"
                f"（受け取った値: {self.horse_numbers}）"
            )
        if self.stake <= 0:
            raise ValueError(f"stake は正の数です（受け取った値: {self.stake}）")


@dataclass(frozen=True)
class PredictionRecord:
    """1レースぶんの予想。発走前に確定させる。"""

    race_id: int
    race_date: str
    logged_at: str
    agent: str            # どの構成のエージェントか（比較のため）
    picks: list[Pick]
    confidence: str = ""  # 高 / 中 / 低 など、エージェント自身の申告
    reasoning: str = ""
    model_probs: dict[str, float] = field(default_factory=dict)  # 馬番→UMAGICの勝率
    # 記録時点で馬体重が発表済みだったか（`D-203`）。`None`は未確認
    # （呼び出し元がチェックしなかった、または確認自体に失敗した場合）。
    # エージェントの自己申告ではなく、サーバー側で実データを見て機械的に
    # 判定する——`selector-v1`が馬体重発表前に記録した実例（9/5、理由欄
    # には正直に書かれていたが記録自体は防がれなかった）を受けて追加した
    weight_confirmed: bool | None = None
    # 記録した時刻のオッズ（`market_snapshot`、`D-214`）と、履歴の健全性（`data_health`）。
    # 複勝・ワイドの発走直前オッズは過去分が取れない（`Q-018`）ので、記録のたびに貯める。
    # 無いとき（旧記録・渡されなかったとき）は `None` で、JSONにも出さない
    market_snapshot: dict | None = None
    data_health: dict | None = None
    # 記録した時点のJRA公式の馬場情報（含水率・クッション値、`track_measure`、`D-216`）。
    # 馬場状態（良・稍重…）の4段階より細かい情報を、後から読み返せるように残す
    track_measure: dict | None = None
    # `selector-v2` が外した候補馬（`{"number", "reason", "note"}`）と、見送りの理由（`D-218`）
    excluded: list[dict] | None = None
    skip_reason: str | None = None
    # 発走予定時刻（JST、ISO形式）と、勝率を出した推論キャッシュの素性（`D-219`）
    post_at: str | None = None
    model_version: dict | None = None

    def to_json(self) -> str:
        d = {
            "race_id": self.race_id, "race_date": self.race_date,
            "logged_at": self.logged_at, "agent": self.agent,
            "confidence": self.confidence, "reasoning": self.reasoning,
            "model_probs": self.model_probs,
            "weight_confirmed": self.weight_confirmed,
            "picks": [
                {"bet_type": p.bet_type, "horse_numbers": p.horse_numbers,
                 "stake": p.stake, "note": p.note}
                for p in self.picks
            ],
        }
        if self.market_snapshot is not None:
            d["market_snapshot"] = self.market_snapshot
        if self.data_health is not None:
            d["data_health"] = self.data_health
        if self.track_measure is not None:
            d["track_measure"] = self.track_measure
        if self.excluded is not None:
            d["excluded"] = self.excluded
        if self.skip_reason is not None:
            d["skip_reason"] = self.skip_reason
        if self.post_at is not None:
            d["post_at"] = self.post_at
        if self.model_version is not None:
            d["model_version"] = self.model_version
        return json.dumps(d, ensure_ascii=False)


def post_at_iso(race: dict) -> str | None:
    """出馬表の `date` と `post_time`（"15:40"）→ 発走予定時刻（JST）。どちらか無ければ `None`。"""
    if not race.get("date") or not race.get("post_time"):
        return None
    return datetime.fromisoformat(f"{race['date']}T{race['post_time']}").replace(tzinfo=JST).isoformat()


def model_version(cache_meta: dict) -> dict:
    """推論キャッシュのメタ情報から、記録に残す分だけを取り出す。"""
    return {k: cache_meta.get(k) for k in ("trained_through", "built_at", "n_train_races", "n_rounds")}


def reject_if_started(post_at: str | None, now: datetime | None = None) -> None:
    """発走時刻を過ぎていたら `ValueError`。結果の取り込みは数日遅れるので、DBだけでは防げない。"""
    if post_at is not None and (now or datetime.now(JST)) >= datetime.fromisoformat(post_at):
        raise ValueError(f"発走時刻（{post_at}）を過ぎています。"
                         "発走前に記録した予想でなければ検証に使えません（D-195）。")


def _load_raw(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    out = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _validate_rule_agent(record: PredictionRecord) -> None:
    """`selector-v2` の記録が固定ルールに従っているかを確かめる（`D-218`）。

    候補馬は、買うか、理由の区分を付けて外すかのどちらかでなければならない。
    """
    excluded = record.excluded or []
    for e in excluded:
        if e.get("reason") not in EXCLUDE_REASONS:
            raise ValueError(f"excluded の reason={e.get('reason')!r} は対象外です。"
                             f"{sorted(EXCLUDE_REASONS)} のいずれか")
    if record.skip_reason is not None:
        if record.skip_reason not in SKIP_REASONS:
            raise ValueError(f"skip_reason={record.skip_reason!r} は対象外です。"
                             f"{sorted(SKIP_REASONS)} のいずれか")
        if record.picks:
            raise ValueError("見送り（skip_reason）と picks は同時に指定できません")
        if record.skip_reason != "候補をすべて除外":
            return
    snap = record.market_snapshot or {}
    if not snap.get("horses"):
        raise ValueError(f"{RULE_AGENT} の記録には market_snapshot が必要です")
    candidates = set(rule_candidates(snap["horses"])["A"])
    if not candidates:
        raise ValueError("market_snapshot にモデル確率が無く、候補馬を決められません。"
                         "model_probs を渡して market_snapshot を取り直してください")
    out = {int(e["number"]) for e in excluded}
    bought = {n for p in record.picks for n in p.horse_numbers}
    if bought | out != candidates or bought & out:
        raise ValueError(
            f"候補馬 {sorted(candidates)} は、買うか excluded に入れるかのどちらかです"
            f"（買い目: {sorted(bought)}、除外: {sorted(out)}）")


def append_prediction(
    record: PredictionRecord, *, log_path: Path = DEFAULT_LOG_PATH,
    conn: duckdb.DuckDBPyConnection | None = None, now: datetime | None = None,
) -> None:
    """予想を1件追記する。

    `conn`（本番DBへの接続）を渡すと、**対象レースの結果が既に存在する
    場合に拒否する**——結果を見てから書いた予想は検証に使えないため。
    同じ `race_id` × `agent` の重複も拒否する（後出しでの差し替え防止）。
    `record.post_at` を過ぎた記録も拒否する。`selector-v2` では `post_at` が必須（`D-219`）。
    """
    for p in record.picks:
        p.validate()
    reject_if_started(record.post_at, now)
    if record.agent == RULE_AGENT:
        if record.post_at is None:
            raise ValueError("発走時刻（post_at）が分からないため、発走前の記録だと確かめられません。"
                             "出馬表を取り直してください（D-219）")
        _validate_rule_agent(record)
    elif record.excluded is not None or record.skip_reason is not None:
        raise ValueError(f"excluded と skip_reason は {RULE_AGENT} だけが使えます")
    if not record.picks and record.skip_reason is None:
        raise ValueError("picks が空です。買い目を1点以上指定してください")

    if conn is not None:
        exists = conn.execute(
            "SELECT COUNT(*) FROM runners WHERE race_id = ? AND finish_pos IS NOT NULL",
            [record.race_id],
        ).fetchone()[0]
        if exists:
            raise ValueError(
                f"race_id={record.race_id} は既に結果が確定しています。"
                "発走前に記録した予想でなければ検証に使えません（D-195）。"
            )

    for row in _load_raw(log_path):
        if row["race_id"] == record.race_id and row["agent"] == record.agent:
            raise ValueError(
                f"race_id={record.race_id} / agent={record.agent!r} の予想は既にあります。"
                "同じレースへの上書き・後出しはできません（D-195）。"
            )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(record.to_json() + "\n")


def _payout_lookup(conn: duckdb.DuckDBPyConnection, race_ids: list[int]) -> dict:
    """`(race_id, bet_type, frozenset(numbers))` → 払戻（100円単位の倍率）。"""
    rows = conn.execute(
        "SELECT race_id, bet_type, combination, payout FROM payouts "
        "WHERE race_id = ANY(?) AND bet_type IN ('単勝','複勝','ワイド')",
        [race_ids],
    ).fetchall()
    out = {}
    for race_id, bet_type, combination, payout in rows:
        key = (race_id, bet_type, frozenset(int(x) for x in combination))
        out[key] = float(payout) / 100.0
    return out


def _race_roi(stakes: np.ndarray, gross: np.ndarray, *, n_boot: int, seed: int) -> dict:
    """レースを単位にリサンプリングした回収率（`D-078`）。"""
    idx = np.random.default_rng(seed).integers(0, len(stakes), (n_boot, len(stakes)))
    boots = gross[idx].sum(axis=1) / stakes[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_races": len(stakes), "roi": round(float(gross.sum() / stakes.sum()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _candidates_a(row: dict) -> list[int]:
    return rule_candidates((row.get("market_snapshot") or {}).get("horses", []))["A"]


def _baseline_numbers(row: dict, final_popularity: dict[int, int]) -> dict[str, list[int]]:
    """1レースぶんの、機械的な買い方が選ぶ馬番（どちらも複勝で買う、`D-217`）。

    記録時点の `market_snapshot` があればそれを使い、無い旧記録は確定人気で代用する。
    ほかの規則はモデル確率と記録時点のオッズの両方が要るので、旧記録では作れない。
    """
    snap = (row.get("market_snapshot") or {}).get("horses", [])
    pop = {h["number"]: h["popularity"] for h in snap if h.get("popularity")} or final_popularity
    out = {BASELINE_FAVORITES: sorted(pop, key=lambda n: (pop[n], n))[:3]}
    candidates = rule_candidates(snap)
    out[BASELINE_RULE_A] = candidates["A"]
    out[BASELINE_RATIO] = candidates["B"]
    return out


def _is_refunded(race_id: int, pick: dict, scratched: set[tuple[int, int]]) -> bool:
    return any((race_id, n) in scratched for n in pick["horse_numbers"])


def _score_exclusions(
    rows: list[dict], payouts: dict, scratched: set[tuple[int, int]], *, n_boot: int, seed: int,
) -> dict:
    """`selector-v2` が外した候補馬と残した候補馬を、同額の複勝で買った場合の成績（`D-219`）。

    外す判断が得なら、`excluded` の回収率が `kept` を下回る。外した馬が1頭も無いレースは、
    判断をしていないので `kept` にも入れない。
    """
    values: dict[str, list[tuple[int, float]]] = {"excluded": [], "kept": []}
    by_reason: dict[str, list[float]] = {}
    for row in rows:
        reasons = {int(e["number"]): e["reason"] for e in row.get("excluded") or []}
        if not reasons:
            continue
        rid = row["race_id"]
        for n in _candidates_a(row):
            if (rid, n) in scratched:
                continue
            ret = payouts.get((rid, "複勝", frozenset([n])), 0.0)
            values["excluded" if n in reasons else "kept"].append((rid, ret))
            if n in reasons:
                by_reason.setdefault(reasons[n], []).append(ret)

    def summary(pairs: list[tuple[int, float]]) -> dict | None:
        if not pairs:
            return None
        races = sorted({rid for rid, _ in pairs})
        stakes = np.array([sum(1.0 for r, _ in pairs if r == rid) for rid in races])
        gross = np.array([sum(v for r, v in pairs if r == rid) for rid in races])
        return {"n_horses": len(pairs), "n_in_money": sum(v > 0 for _, v in pairs),
                **_race_roi(stakes, gross, n_boot=n_boot, seed=seed)}

    return {
        **{k: summary(v) for k, v in values.items()},
        "by_reason": {k: {"n_horses": len(v), "n_in_money": sum(x > 0 for x in v),
                          "roi": round(float(np.mean(v)), 4)} for k, v in sorted(by_reason.items())},
    }


def _compare_with_baselines(
    conn: duckdb.DuckDBPyConnection, rows: list[dict], payouts: dict,
    scratched: set[tuple[int, int]], *, n_boot: int, seed: int,
) -> dict:
    """記録した買い目を、同じレースを機械的に買った場合と比べる（`D-217`）。

    各レースの賭け金の合計は記録と揃え、選ばれた馬に均等に割る。記録後に取消・除外になった馬は、
    どちらの側でも返還として賭け金から除く（`D-219`）。全て返還のレースは比べない。
    """
    popularity: dict[int, dict[int, int]] = {}
    for rid, number, pop in conn.execute(
        "SELECT race_id, number, popularity FROM runners "
        "WHERE race_id = ANY(?) AND popularity IS NOT NULL", [[r["race_id"] for r in rows]],
    ).fetchall():
        popularity.setdefault(rid, {})[number] = pop

    per_rule: dict[str, list[tuple[float, float, float]]] = {}
    for row in rows:
        rid = row["race_id"]
        picks = [p for p in row["picks"] if not _is_refunded(rid, p, scratched)]
        if not picks:
            continue
        stake = sum(p["stake"] for p in picks)
        gross = sum(payouts.get((rid, p["bet_type"], frozenset(p["horse_numbers"])), 0.0)
                    * p["stake"] for p in picks)
        for name, numbers in _baseline_numbers(row, popularity.get(rid, {})).items():
            numbers = [n for n in numbers if (rid, n) not in scratched]
            if numbers:
                base = np.mean([payouts.get((rid, "複勝", frozenset([n])), 0.0) for n in numbers])
                per_rule.setdefault(name, []).append((stake, gross, stake * float(base)))

    out = {}
    for name, values in per_rule.items():
        stakes, gross, base = (np.array(v) for v in zip(*values))
        diff = _race_roi(stakes, gross - base, n_boot=n_boot, seed=seed)
        out[name] = {
            "n_races": len(stakes),
            "agent": _race_roi(stakes, gross, n_boot=n_boot, seed=seed),
            "baseline": _race_roi(stakes, base, n_boot=n_boot, seed=seed),
            "diff": {"roi": diff["roi"], "ci95": diff["ci95"]},
        }
    return out


def score_predictions(
    conn: duckdb.DuckDBPyConnection, *, log_path: Path = DEFAULT_LOG_PATH,
    agent: str | None = None, n_boot: int = 2000, seed: int = 42,
) -> dict:
    """記録済みの予想を、結果が確定したものだけ採点する。

    戻り値は券種別・全体の `n`・回収率・95%信頼区間（`D-008` の規律。
    リサンプリング単位はレース、`D-078`）。取消・除外で返還になった買い目は、賭け金にも
    点数にも入れず `n_bets_refunded` に数える（`D-219`）。**結果が未確定のレースは除外する。**
    `vs_baselines` は機械的な買い方との対比較で、リサンプリング単位はレース（`D-217`）。
    `exclusions` は、外した候補馬と残した候補馬の比較（`D-219`）。
    """
    raw = _load_raw(log_path)
    if agent is not None:
        raw = [r for r in raw if r["agent"] == agent]
    if not raw:
        return {"n_races_logged": 0, "n_races_settled": 0, "bets": [], "by_bet_type": {},
                "overall": None, "note": "記録がありません。"}

    race_ids = sorted({r["race_id"] for r in raw})
    settled = {
        rid for (rid,) in conn.execute(
            "SELECT DISTINCT race_id FROM runners "
            "WHERE race_id = ANY(?) AND finish_pos IS NOT NULL", [race_ids],
        ).fetchall()
    }
    payouts = _payout_lookup(conn, sorted(settled))
    scratched = set(conn.execute(
        "SELECT race_id, number FROM runners WHERE race_id = ANY(?) AND status = ANY(?)",
        [sorted(settled), sorted(REFUND_STATUSES)],
    ).fetchall())

    bets = []
    n_refunded = 0
    for row in raw:
        if row["race_id"] not in settled:
            continue
        for p in row["picks"]:
            if _is_refunded(row["race_id"], p, scratched):
                n_refunded += 1
                continue
            key = (row["race_id"], p["bet_type"], frozenset(p["horse_numbers"]))
            ret = payouts.get(key, 0.0)  # 払戻表に無い＝不的中
            bets.append({
                "race_id": row["race_id"], "agent": row["agent"],
                "bet_type": p["bet_type"], "horse_numbers": p["horse_numbers"],
                "stake": p["stake"], "payout_ratio": ret,
                "profit": ret * p["stake"] - p["stake"],
            })

    def summarize(rows: list[dict]) -> dict | None:
        if not rows:
            return None
        races = sorted({b["race_id"] for b in rows})
        stakes = np.array([sum(b["stake"] for b in rows if b["race_id"] == r) for r in races])
        gross = np.array([sum(b["payout_ratio"] * b["stake"] for b in rows if b["race_id"] == r)
                          for r in races])
        return {
            "n_bets": len(rows), **_race_roi(stakes, gross, n_boot=n_boot, seed=seed),
            "hit_rate": round(float(np.mean([b["payout_ratio"] > 0 for b in rows])), 4),
        }

    by_type = {}
    for bt in sorted({b["bet_type"] for b in bets}):
        by_type[bt] = summarize([b for b in bets if b["bet_type"] == bt])

    n_settled = len({r["race_id"] for r in raw if r["race_id"] in settled})
    n_weight_unconfirmed = sum(1 for r in raw if r.get("weight_confirmed") is False)
    result = {
        "n_races_logged": len({r["race_id"] for r in raw}),
        "n_races_settled": n_settled,
        "by_bet_type": by_type,
        "overall": summarize(bets),
        "vs_baselines": _compare_with_baselines(
            conn, [r for r in raw if r["race_id"] in settled and r["picks"]], payouts, scratched,
            n_boot=n_boot, seed=seed),
        "exclusions": _score_exclusions(
            [r for r in raw if r["race_id"] in settled], payouts, scratched, n_boot=n_boot, seed=seed),
        "caveat": (
            f"D-008の規律: 単勝回収率の標準誤差は概算 4/√n。"
            f"現在 n={len(bets)} 点で、この規模では回収率の差を主張できない可能性が高い。"
            "信頼区間を必ず添えて報告すること。"
        ),
    }
    if n_refunded:
        result["n_bets_refunded"] = n_refunded
    n_skipped = sum(1 for r in raw if r.get("skip_reason"))
    if n_skipped:
        result["n_races_skipped"] = n_skipped  # 見送り。回収率には入らない（`D-218`）
    if n_weight_unconfirmed:
        result["warning"] = (
            f"{n_weight_unconfirmed}件が馬体重未発表の状態で記録されている"
            "（運用ランブック1.2節違反、`D-203`）。f603_unavailableのskewが"
            "乗った暫定値に基づく記録であり、本命としての評価には使わないこと。"
        )
    return result


def list_predictions(
    *, log_path: Path = DEFAULT_LOG_PATH, agent: str | None = None,
) -> pl.DataFrame:
    """記録済みの予想を一覧で返す（採点はしない）。"""
    raw = _load_raw(log_path)
    if agent is not None:
        raw = [r for r in raw if r["agent"] == agent]
    if not raw:
        return pl.DataFrame(schema={
            "race_id": pl.Int64, "race_date": pl.Utf8, "agent": pl.Utf8,
            "confidence": pl.Utf8, "n_picks": pl.Int64, "logged_at": pl.Utf8,
            "weight_confirmed": pl.Boolean,
        })
    return pl.DataFrame([{
        "race_id": r["race_id"], "race_date": r["race_date"], "agent": r["agent"],
        "confidence": r.get("confidence", ""), "n_picks": len(r["picks"]),
        "logged_at": r["logged_at"], "weight_confirmed": r.get("weight_confirmed"),
    } for r in raw])


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
