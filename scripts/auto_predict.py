"""G1/G2/G3開催前トリガーの自動化（試験導入）。

`docs/mcp-server.md`の`predict_race`/`explain_race`/`suggest_exotic_bets`と
同じロジックをMCPサーバーを介さず直接呼び出す、Cron起動用の軽量版。決定論的に
計算できる部分（モデル勝率・SHAP内訳・Harville組み合わせ確率）だけをここで
計算する。

**ここでは計算できないもの**: 単勝オッズ、`query_history`相当の過去データ
照会、当日の定性情報（追い切り・乗り替わり・陣営コメント等）。オッズは
netkeibaの`shutuba`ページ・モバイル版オッズページ（`race.sp.netkeiba.com/
?pid=odds_view`）のどちらも実測したところJavaScriptで後から埋める方式で、
静的HTMLの時点では常に`---.-`のプレースホルダのままだった（本スクリプト
実装時に確認済み）。これらは`selector-v1`の手順（`data/
claude_desktop_selector_agent.md`）のステップ4・5・6に相当し、Cronで
起動されたエージェント自身がWeb検索・`data/umagic.duckdb`への直接SQL
（読み取り専用）で補う必要がある。**この分担が崩れると`selector-v1`と
同等の予想にならない**——市場乖離だけを計算してこのスクリプトの出力を
右から左に流すだけでは不十分（`D-208`で最初に見落とした点）。

出力: 標準出力にJSON。`weight_confirmed=false`の場合はモデル勝率を計算せず
その旨だけを返す（Cron側で「まだ」と判断してリトライできるように）。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
import polars as pl  # noqa: E402

from umagic.cache import LocalCacheFetcher, RobotsDisallowed  # noqa: E402
from umagic.harville import SUPPORTED_BET_TYPES, top_combos  # noqa: E402
from umagic import inference  # noqa: E402
from umagic.inference import build_overlay  # noqa: E402
from umagic.pedigree import pedigree_for_entries  # noqa: E402
from umagic.production_model import (  # noqa: E402
    CACHE_META_FILENAME,
    explain_with_cache,
    predict_with_cache,
)
from umagic.prediction_log import model_version, post_at_iso  # noqa: E402
from umagic.sources.netkeiba import PostPositionsNotDrawn, parse_shutuba  # noqa: E402
from umagic.market_snapshot import fetch_snapshot  # noqa: E402
from umagic.track_measure import course_of, fetch_track_measure  # noqa: E402
from umagic.race_context import (  # noqa: E402
    compute_data_health,
    fetch_horse_rows,
    fetch_training,
    parse_iso,
    summarize_horse_form,
)

PREDICTION_CACHE_DIR = ROOT / "data" / "prediction_cache"
UA = "umagic-research/1.0 (contact: ricky.big.h@gmail.com)"
# 血統が空の出走馬を取る時間の上限（1頭5秒なので、18頭で最大90秒）。`D-215`
PEDIGREE_BUDGET_SEC = 150.0


def _fetch_shutuba(race_id: str, fetcher: LocalCacheFetcher):
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    page = fetcher.get(url, source="netkeiba_jra", page_kind="shutuba", source_key=race_id)
    return parse_shutuba(page)


def run(race_id: str) -> dict:
    fetcher = LocalCacheFetcher(cache_dir=ROOT / "data" / "cache", user_agent=UA, min_interval=5.0)
    try:
        shutuba = _fetch_shutuba(race_id, fetcher)
    except RobotsDisallowed as e:
        return {"race_id": race_id, "error": f"robots.txt拒否: {e}"}
    except PostPositionsNotDrawn as e:
        return {"race_id": race_id, "status": "not_drawn", "detail": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"race_id": race_id, "error": f"{type(e).__name__}: {e}"}

    if not shutuba.entries:
        return {"race_id": race_id, "status": "no_entries"}

    weight_confirmed = all(e.get("horse_weight") is not None for e in shutuba.entries)
    result = {
        "race_id": race_id,
        "race": {k: (str(v) if isinstance(v, date) else v) for k, v in shutuba.race.items()},
        "weight_confirmed": weight_confirmed,
        "n_entries": len(shutuba.entries),
    }
    if not weight_confirmed:
        result["status"] = "weight_not_yet"
        return result

    meta_path = PREDICTION_CACHE_DIR / CACHE_META_FILENAME
    if not meta_path.exists():
        result["error"] = f"推論キャッシュがありません: {meta_path}"
        return result

    # 血統が空の馬（2025年以降にデビューした馬は、`fetch_pedigree.py` が届くまで空）を、
    # 予測の直前に補う。本番DBは書き換えず、重ねたビュー上で上書きする（`D-215`）
    try:
        pedigree, pedigree_fill = pedigree_for_entries(
            fetcher, inference.PROD_DB_PATH, shutuba, time_budget_sec=PEDIGREE_BUDGET_SEC)
    except Exception as e:  # noqa: BLE001
        pedigree, pedigree_fill = {}, {"error": f"{type(e).__name__}: {e}"}
    result["pedigree_fill"] = pedigree_fill

    conn = duckdb.connect(":memory:")
    try:
        rid = build_overlay(conn, shutuba, pedigree=pedigree)
    except ValueError as e:
        conn.close()
        result["error"] = f"重ね合わせ失敗（既に結果確定済みの可能性）: {e}"
        return result

    target_date = shutuba.race["date"]
    cache_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trained_through = date.fromisoformat(cache_meta["trained_through"])
    gap_days = max(0, (target_date - trained_through).days - 1)

    out = predict_with_cache(conn, rid, target_date, PREDICTION_CACHE_DIR)
    # explain_race（D-192）と同じSHAP内訳。selector-v1の手順3に相当し、
    # 「モデルはこの馬の何を高く見ているか」をF-xxx単位で示す——市場との
    # 乖離だけを見て終わらせないための核心ステップ（`docs/mcp-server.md`）
    contrib = explain_with_cache(conn, rid, target_date, PREDICTION_CACHE_DIR, top_k=6)

    numbers = conn.execute("SELECT horse_id, number FROM runners WHERE race_id = ?", [rid]).pl()
    entry_names = pl.DataFrame([
        {"number": e["number"], "horse_name": e["horse_name"]} for e in shutuba.entries
    ])
    joined = (
        out.join(numbers, on="horse_id", how="inner")
        .join(entry_names, on="number", how="left")
        .select(["number", "horse_name", "win_prob"])
        .sort("win_prob", descending=True)
    )
    contrib_joined = contrib.join(numbers, on="horse_id", how="inner").join(entry_names, on="number", how="left")
    health = compute_data_health(conn, rid, target_date)
    conn.close()

    win_prob = {int(r["number"]): float(r["win_prob"]) for r in joined.iter_rows(named=True)}
    horse_names = {int(r["number"]): r["horse_name"] for r in joined.iter_rows(named=True)}

    drivers_by_horse: dict[int, list[dict]] = {}
    for r in contrib_joined.iter_rows(named=True):
        drivers_by_horse.setdefault(r["number"], []).append({
            "feature": r["family"], "label": r["label"],
            "contribution": round(r["contribution"], 4),
        })

    combos = {}
    for bet_type in sorted(SUPPORTED_BET_TYPES):
        top = top_combos(win_prob, bet_type, top_n=8)
        combos[bet_type] = [{"numbers": c.numbers, "prob": round(c.prob, 5)} for c in top]

    result.update({
        "status": "ready",
        "training_data_gap_days": gap_days,
        "post_at": post_at_iso(shutuba.race),
        "model_version": model_version(cache_meta),
        "predictions": [
            {
                "number": n, "horse_name": horse_names[n], "win_prob": round(p, 4),
                "drivers": drivers_by_horse.get(n, []),
            }
            for n, p in sorted(win_prob.items(), key=lambda kv: -kv[1])
        ],
        "harville_combos": combos,
        # `D-214`: モデルが見ている履歴の健全性。履歴が短い・古い馬の勝率は割り引いて読む
        "data_health": health,
        "caveat": "drivers（explain_race相当）はスコアのスケールで、レース内の"
                  "相対比較にのみ意味がある（確率への直接の寄与ではない）。",
    })
    result.update(_live_context(race_id, shutuba, target_date, health, win_prob))
    return result


def _live_context(race_id: str, shutuba, target_date, health: dict, win_prob: dict[int, float]) -> dict:
    """馬ごとの全走成績・調教評価・発走前オッズ（`D-214`）。

    16頭で約90秒かかる（1ページ5秒の間隔、`D-014`）。**報告済みのフラグがあるレースでは
    取らない**——Cronは15分おきに何度もこのスクリプトを呼ぶので、報告後に毎回取り直さない
    ようにするため。取得に失敗した部分は、理由を残して続ける。
    """
    if (ROOT / "data" / f"auto_predict_reported_{race_id}.flag").exists():
        return {"live_context": "skipped_already_reported"}
    fetcher = LocalCacheFetcher(cache_dir=ROOT / "data" / "cache", user_agent=UA, min_interval=5.0)
    errors: list[dict] = []
    db_last = {h["number"]: h["last_start_date"] for h in health["horses"]}
    db_n = {h["number"]: h["n_prior_starts"] for h in health["horses"]}

    market = None
    try:
        market = fetch_snapshot(fetcher, race_id, model_probs=win_prob)
        if not market["horses"]:
            errors.append({"market_snapshot": "オッズが取得できなかった（未公開、またはページ構造の想定外）"})
            market = None
    except Exception as e:  # noqa: BLE001
        errors.append({"market_snapshot": f"{type(e).__name__}: {e}"})

    # JRA公式の含水率・クッション値（`D-216`）。当日の馬場傾向をWeb検索で探す代わりに使う
    track = None
    try:
        track = fetch_track_measure(fetcher, course_of(race_id), target_date=target_date)
    except Exception as e:  # noqa: BLE001
        errors.append({"track_measure": f"{type(e).__name__}: {e}"})

    training: dict = {}
    try:
        training = fetch_training(fetcher, race_id)
    except Exception as e:  # noqa: BLE001
        errors.append({"training": f"{type(e).__name__}: {e}"})

    form = []
    for e in shutuba.entries:
        key = e.get("horse_source_key")
        if not key:
            errors.append({"number": e["number"], "horse_form": "netkeibaのIDが無い馬（海外調教馬など）"})
            continue
        try:
            rows = fetch_horse_rows(fetcher, key)
        except Exception as ex:  # noqa: BLE001
            errors.append({"number": e["number"], "horse_form": f"{type(ex).__name__}: {ex}"})
            continue
        last = parse_iso(db_last[e["number"]]) if db_last.get(e["number"]) else None
        form.append({"number": e["number"], "horse_name": e["horse_name"],
                     **summarize_horse_form(rows, target_date, last, db_n_starts=db_n.get(e["number"], 0)),
                     "training": training.get(e["number"])})
    return {"market_snapshot": market, "track_measure": track, "horse_form": form,
            "live_context_errors": errors}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("使い方: uv run python scripts/auto_predict.py <race_id>", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=2))
