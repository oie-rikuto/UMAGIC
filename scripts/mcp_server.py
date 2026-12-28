#!/usr/bin/env python3
"""UMAGICをLLMエージェントに接続するMCPサーバー（`Q-048`、着手条件を
ユーザーが明示的に解除。手が空いた時間の実験実装、`D-181`/`D-182`の続き）。

`Q-048`が挙げていた2つの前提——出馬表パーサー・運用推論パス——は
`D-181`で揃った。ここではその上にツールを載せる。

    predict_race      まだ発走していないレースの勝率を予測する
                       （`src/umagic/inference.py` + 推論キャッシュ
                       `D-183`。対象レース1件だけ特徴量計算する高速経路。
                       キャッシュが無い場合は先に
                       `scripts/build_prediction_cache.py` を実行すること）
    explain_race      同じレースの**スコアの内訳**を`F-xxx`単位で返す
                       （`D-192`。SHAP値。モデルが「なぜ」その評価をした
                       かを、人手で計算できない量に分解して見せる）
    suggest_exotic_bets  馬連/馬単/ワイド/3連複/3連単の組み合わせを
                       Harville近似で概算する（`D-202`）。参考値であり
                       検証不能——log_predictionでは記録・採点できない
    query_history     本番DB（38,000レース超）に読み取り専用SQLを投げる
                       （`D-192`。過去の傾向を自由に問い合わせる）
    log_prediction    **発走前に**予想を記録する（`D-195`）。結果確定済み
                       のレースは拒否する
    score_agent       記録済みの予想を採点する（`D-195`。信頼区間つき）
    list_logged_predictions  記録の一覧
    horse_form        出走馬の全走成績（地方・海外を含む）と調教評価、モデルが見ていない
                       走の検出（`D-214`）。レースのたびに呼ぶ
    market_snapshot   単勝・複勝・ワイドのオッズを取得時刻つきで返す（`D-214`）。
                       `log_prediction` に渡して、記録した時刻のオッズを残す
    track_measure     JRA公式の含水率・クッション値を、測定時刻つきで返す（`D-216`）。
                       当日の馬場傾向をWeb検索で探す代わりに使う
    lookup_doc        `D-xxx`/`Q-xxx`/`R-xxx`/`F-xxx` の全文を1件返す
                       （それぞれ `decisions.md`/`open-questions.md`/
                       `requirements.md`/`domain-knowledge.md`）
    search_docs       上記4ファイルをキーワード横断検索する
    list_source_files `src/umagic/` または `docs/` 配下のファイル一覧を返す
    read_source       上記配下の `.py`/`.md` ファイルの中身を返す
                       （実装本体・仕様書を直接読ませる。`docs-writing.md`
                       の「なぜ」（decisions.md）と「何を作るか」（spec/）
                       の分離はそのままエージェント側にも渡る）

**市場に対する優位は未確認のまま**（`D-119`〜`D-180`）。`predict_race`
が返す確率をそのまま賭けの根拠にしないこと——`R-030`が要求する「市場への
上乗せ」は実証されていない。

使い方（stdio transport、Claude Desktop 等から接続する想定）:
    uv run python scripts/mcp_server.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import duckdb
import polars as pl
from mcp.server.mcpserver import MCPServer

from umagic.cache import LocalCacheFetcher, RobotsDisallowed
from umagic.harville import SUPPORTED_BET_TYPES as HARVILLE_BET_TYPES
from umagic.harville import top_combos
from umagic import inference
from umagic.inference import build_overlay
from umagic.pedigree import pedigree_for_entries
from umagic.production_model import (
    CACHE_META_FILENAME,
    explain_with_cache,
    predict_with_cache,
)
from umagic.prediction_log import (
    DEFAULT_LOG_PATH,
    Pick,
    PredictionRecord,
    append_prediction,
    list_predictions,
    model_version,
    now_iso,
    post_at_iso,
    score_predictions,
)
from umagic.backup import try_backup_records
from umagic.market_snapshot import fetch_snapshot
from umagic.track_measure import course_of, fetch_track_measure
from umagic.race_context import (
    compute_data_health,
    fetch_horse_rows,
    fetch_training,
    parse_iso,
    summarize_horse_form,
)
from umagic.sources.netkeiba import PostPositionsNotDrawn, parse_shutuba

ROOT = Path(__file__).parent.parent
UA = "UMAGIC-dev/0.1 (personal research; contact: repository owner)"
PREDICTION_CACHE_DIR = ROOT / "data" / "prediction_cache"

# ID接頭辞 → (ファイル, 見出しレベル)。`docs-writing.md` のID体系どおり
# （decisions.md/open-questions.md は `## D-xxx`、requirements.md は
# `### R-xxx`、domain-knowledge.md は `#### F-xxx`）
_DOC_CONFIG = {
    "D": (ROOT / "docs" / "decisions.md", 2),
    "Q": (ROOT / "docs" / "open-questions.md", 2),
    "R": (ROOT / "docs" / "requirements.md", 3),
    "F": (ROOT / "docs" / "domain-knowledge.md", 4),
}

# `read_source`/`list_source_files` が読める範囲。リポジトリ外への
# パストラバーサルを防ぐため、許可ディレクトリの実体パスに限定する
_READABLE_ROOTS = [(ROOT / "src" / "umagic").resolve(), (ROOT / "docs").resolve()]

server = MCPServer(
    name="umagic",
    instructions=(
        "JRA平地G1中心の競馬予測プロジェクト（UMAGIC）へのアクセスを提供する。"
        "predict_raceはまだ発走していないレースの勝率を予測するが、"
        "市場（単勝オッズ）に対する優位は未確認（D-119〜D-180）。"
        "確率をそのまま賭けの根拠にしないこと。"
    ),
)


def _fetch_shutuba_safe(race_id: str):
    """出馬表を取得・パースする。**失敗時は例外を投げず `dict` を返す**（`D-200`）。

    `fetcher.get()`（ライブのネットワーク取得、`D-199`で常時ライブ化）は
    `predict_race`/`explain_race` のどちらにも共通する経路だが、従来
    ここに例外処理が無く、ネットワークエラー（タイムアウト・DNS失敗・
    `robots.txt`拒否等）が起きると`UnexpectedToolError`という素の例外
    としてプロトコル層まで漏れていた——実運用でこの形の失敗が実際に
    発生し、原因の特定が難しくなった（`D-200`）。

    戻り値: 成功時は `ParsedShutuba`、失敗時は `{"error": ..., ...}` の
    `dict`。呼び出し側は `isinstance(result, dict)` で判定すること。
    """
    fetcher = LocalCacheFetcher(cache_dir=ROOT / "data" / "cache", user_agent=UA, min_interval=5.0)
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    try:
        page = fetcher.get(url, source="netkeiba_jra", page_kind="shutuba", source_key=race_id)
    except RobotsDisallowed as e:
        return {"error": f"robots.txtにより取得が禁止されています: {e}"}
    except Exception as e:  # noqa: BLE001 — 原因不明のネットワーク障害もそのまま伝える
        return {"error": f"出馬表の取得に失敗しました（{type(e).__name__}）: {e}",
                "hint": "ネットワーク到達性の問題の可能性がある。時間をおいて再試行するか、"
                        "python scripts/mcp_server.py を直接実行してこのエラーが"
                        "再現するか確認すること。"}

    try:
        shutuba = parse_shutuba(page)
    except PostPositionsNotDrawn as e:
        return {"error": str(e), "retry_later": True}
    except Exception as e:  # noqa: BLE001 — パーサーの未知の欠陥も原因が見える形で返す
        return {"error": f"出馬表の解析に失敗しました（{type(e).__name__}）: {e}"}

    if not shutuba.entries:
        return {"error": "出馬表が取得できませんでした（未公開、またはページ構造の想定外）"}
    return shutuba


@server.tool()
def predict_race(race_id: str) -> dict:
    """まだ発走していないJRAレースの各馬の勝率を予測する。

    `race_id` は12桁の netkeiba レースID（例: "202606030811"）。出馬表
    （発走の数日前から公開）を取得・パースし、`data/umagic.duckdb`
    （書き換えない）に対象レースを重ね合わせて、事前に作った推論キャッシュ
    （`scripts/build_prediction_cache.py`、`D-183`）で予測する——対象
    レース1件だけ特徴量計算する高速経路（本番DB全履歴の再学習はしない）。

    **キャッシュが無い場合はエラーを返す。** 先に
    `uv run python scripts/build_prediction_cache.py` を実行すること
    （本番DBを更新した後も再実行が必要）。

    戻り値の `win_prob` は市場（単勝オッズ）に対する優位が未実証の値
    （`D-119`〜`D-180`）——賭けの根拠にはしないこと。
    """
    meta_path = PREDICTION_CACHE_DIR / CACHE_META_FILENAME
    if not meta_path.exists():
        return {"error": f"推論キャッシュがありません: {meta_path}。"
                          "先に scripts/build_prediction_cache.py を実行してください。"}

    shutuba = _fetch_shutuba_safe(race_id)
    if isinstance(shutuba, dict):
        return shutuba

    conn = duckdb.connect(":memory:")
    try:
        rid, pedigree_fill = _build_overlay_with_pedigree(conn, shutuba)
    except ValueError as e:  # D-184 の重複ガード。生の例外にせず理由を返す
        conn.close()
        return {"error": str(e),
                "hint": "既に結果が確定しているレースです。過去レースの成績は "
                        "query_history で引けます。"}
    target_date = shutuba.race["date"]

    cache_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trained_through = date.fromisoformat(cache_meta["trained_through"])
    gap_days = max(0, (target_date - trained_through).days - 1)

    out = predict_with_cache(conn, rid, target_date, PREDICTION_CACHE_DIR)

    numbers = conn.execute("SELECT horse_id, number FROM runners WHERE race_id = ?", [rid]).pl()
    entry_names = pl.DataFrame([
        {"number": e["number"], "horse_name": e["horse_name"]} for e in shutuba.entries
    ])
    result = (
        out.join(numbers, on="horse_id", how="inner")
        .join(entry_names, on="number", how="left")
        .select(["number", "horse_name", "win_prob"])
        .sort("win_prob", descending=True)
    )
    health = compute_data_health(conn, rid, target_date)
    conn.close()

    return {
        "race": {
            "title": shutuba.race["title"], "date": str(target_date),
            "course": shutuba.race["course"], "race_number": shutuba.race["race_number"],
            "grade": shutuba.race["grade"], "race_class": shutuba.race["race_class"],
        },
        "training_data_gap_days": gap_days,
        "predictions": [
            {"number": r["number"], "horse_name": r["horse_name"], "win_prob": round(r["win_prob"], 4)}
            for r in result.iter_rows(named=True)
        ],
        # `D-214`: モデルが見ている履歴の健全性。履歴が短い・古い馬の勝率は割り引いて読む
        "data_health": health,
        # `D-215`: DBに血統が無かった馬の血統を、予測の直前に取って補った結果。`remaining_numbers` が
        # 空でなければ時間切れで、同じ引数でもう一度呼ぶと続きを取る（`data_health.pedigree_missing_numbers` が残りの馬）
        "pedigree_fill": pedigree_fill,
        "caveat": "市場（単勝オッズ）に対する優位は未実証（D-119〜D-180）。賭けの根拠にしないこと。",
    }


# --- 出走馬の補助情報（`D-214`）-------------------------------------------------
#
# ネットワークの取得は、プロセスで1つの `LocalCacheFetcher` を共有する。インスタンスごとに
# 持つと、ツールの呼び出しをまたいで5秒の間隔（`D-014` 条件2）が守られない。
# 馬ページ・調教ページ・オッズは、レースのたびに変わるので `bypass_cache=True`（読み書きしない）。

_live_fetcher_instance: LocalCacheFetcher | None = None
_form_memory: dict[str, tuple[float, list[dict]]] = {}  # 馬のID → (取得時刻, 成績表の行)
_FORM_TTL_SEC = 900.0


def _live_fetcher() -> LocalCacheFetcher:
    global _live_fetcher_instance
    if _live_fetcher_instance is None:
        _live_fetcher_instance = LocalCacheFetcher(
            cache_dir=ROOT / "data" / "cache", user_agent=UA, min_interval=5.0)
    return _live_fetcher_instance


# 血統が空の出走馬を、予測の直前に取る時間の上限。ツールの呼び出しが長すぎて切られないよう、
# 1頭5秒（`D-014`）で8頭ぶん。取り切れなければ `pedigree_fill.remaining_numbers` に残り、
# 取得済みのページはキャッシュされるので、同じ引数で呼び直すと続きから進む（`D-215`）
_PEDIGREE_BUDGET_SEC = 40.0


def _build_overlay_with_pedigree(conn, shutuba) -> tuple[int, dict]:
    """`build_overlay` の前に、DBに血統が無い出走馬の血統を取って重ねる。取得に失敗しても予測は続ける。"""
    try:
        pedigree, fill = pedigree_for_entries(
            _live_fetcher(), inference.PROD_DB_PATH, shutuba, time_budget_sec=_PEDIGREE_BUDGET_SEC)
    except Exception as e:  # noqa: BLE001
        pedigree, fill = {}, {"error": f"{type(e).__name__}: {e}"}
    return build_overlay(conn, shutuba, pedigree=pedigree), fill


def _horse_rows(horse_key: str) -> list[dict]:
    """馬ページの成績表。同じプロセスで15分以内なら取り直さない。"""
    import time
    hit = _form_memory.get(horse_key)
    if hit and time.monotonic() - hit[0] < _FORM_TTL_SEC:
        return hit[1]
    rows = fetch_horse_rows(_live_fetcher(), horse_key)
    _form_memory[horse_key] = (time.monotonic(), rows)
    return rows


@server.tool()
def horse_form(race_id: str, numbers: list[int] | None = None, last_n: int = 5,
               time_budget_sec: float = 45.0) -> dict:
    """出走馬ごとの**全走成績（地方・海外を含む）**と、調教の評価を返す（`D-214`）。

    UMAGICのDBはJRAの走しか持たない。地方交流重賞を勝ち続けてきた馬も、海外帰りの馬も、
    モデルからは「履歴が少ない・古い馬」に見える（チャンピオンズCを勝ったミッキーファイトが
    その例）。このツールは netkeiba の馬ページ（`/horse/result/<id>/`）から、馬ごとに
    直近`last_n`走と次の項目を返す。**レースのたびに呼ぶこと。**

    - `n_non_jra_12m` / `non_jra_12m_wins`: 直近12か月の地方・海外の走と勝ち数
    - `stakes_wins_24m`: 直近24か月の重賞勝ち（地方交流を含む）
    - `jra_starts_missing_from_db`: 馬ページにあるJRAの走で、UMAGICのDBの最終出走日より後のもの。
      **ここに走があるなら、モデルが見ていない走がある**（取り込み漏れか、取り込みの遅れ）
    - `training`: 調教ページの評価（一言とA〜Dの記号）。追い切りの時計は取れない

    1頭5秒の間隔（`D-014`）を守るため、16頭で約80秒かかる。ツールの呼び出しが長すぎて切られる
    のを避けるため、`time_budget_sec`（既定45秒）を使い切ったら、そこで止めて
    `remaining_numbers` を返す。**`remaining_numbers` が空になるまで、同じ引数で繰り返し呼ぶ**
    （取得済みの馬は15分間は取り直さない）。`numbers` で馬番を絞ることもできる。
    """
    import time
    shutuba = _fetch_shutuba_safe(race_id)
    if isinstance(shutuba, dict):
        return shutuba
    target_date = shutuba.race["date"]

    conn = duckdb.connect(":memory:")
    try:
        rid = build_overlay(conn, shutuba)
        health = compute_data_health(conn, rid, target_date)
    except ValueError as e:
        conn.close()
        return {"error": str(e), "hint": "既に結果が確定しているレースです。"}
    conn.close()
    db_last = {h["number"]: h["last_start_date"] for h in health["horses"]}
    db_n = {h["number"]: h["n_prior_starts"] for h in health["horses"]}

    entries = [e for e in shutuba.entries if numbers is None or e["number"] in numbers]
    started = time.monotonic()
    horses, remaining, errors = [], [], []
    for e in entries:
        key = e.get("horse_source_key")
        if not key:
            errors.append({"number": e["number"], "error": "netkeibaのIDが無い馬（海外調教馬など）"})
            continue
        fresh = key not in _form_memory or time.monotonic() - _form_memory[key][0] >= _FORM_TTL_SEC
        if fresh and time.monotonic() - started > time_budget_sec:
            remaining.append(e["number"])
            continue
        try:
            rows = _horse_rows(key)
        except RobotsDisallowed as ex:
            return {"error": f"robots.txtにより取得が禁止されています: {ex}"}
        except Exception as ex:  # noqa: BLE001
            errors.append({"number": e["number"], "error": f"{type(ex).__name__}: {ex}"})
            continue
        last = parse_iso(db_last[e["number"]]) if db_last.get(e["number"]) else None
        horses.append({"number": e["number"], "horse_name": e["horse_name"],
                       **summarize_horse_form(rows, target_date, last, last_n, db_n.get(e["number"], 0))})

    training: dict[int, dict] = {}
    try:
        training = fetch_training(_live_fetcher(), race_id)
    except Exception as ex:  # noqa: BLE001 — 調教が取れなくても全走成績は返す
        errors.append({"training": f"{type(ex).__name__}: {ex}"})
    for h in horses:
        h["training"] = training.get(h["number"])

    return {
        "race_id": int(race_id), "target_date": str(target_date),
        "horses": horses, "remaining_numbers": remaining, "errors": errors,
        "caveat": ("全走成績は公開情報で、市場はほぼ織り込んでいる。モデルが見ていない走を補うための"
                   "ものであり、これだけで優位は生まれない。"),
    }


@server.tool()
def market_snapshot(race_id: str, model_probs: dict | None = None) -> dict:
    """発走前の**単勝・複勝・ワイドのオッズ**を、取得時刻つきで1つにまとめて返す（`D-214`）。

    Yahoo!スポーツ競馬のオッズページ（中間オッズ。締切までに動く）から、馬ごとの単勝・複勝（幅）、
    市場確率 `normalize(1/単勝オッズ)`、ワイドの全組み合わせを返す。`model_probs`（馬番→勝率、
    `predict_race` の値）を渡すと、馬ごとに比（モデル÷市場）も付く。

    **返った辞書をそのまま `log_prediction` の `market_snapshot` に渡すこと。** 記録した時刻の
    オッズが残り、複勝・ワイドの発走直前オッズが蓄積される（`Q-018`）。2ページを取るので約10秒。
    """
    try:
        snap = fetch_snapshot(
            _live_fetcher(), race_id,
            model_probs={int(k): float(v) for k, v in model_probs.items()} if model_probs else None)
    except RobotsDisallowed as e:
        return {"error": f"robots.txtにより取得が禁止されています: {e}"}
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"オッズの取得に失敗しました（{type(e).__name__}）: {e}"}
    if not snap["horses"]:
        return {"error": "オッズが取得できませんでした（未公開、またはページ構造の想定外）"}
    return snap


@server.tool()
def track_measure(race_id: str, date: str | None = None) -> dict:
    """そのレースの開催場の、**JRA公式の含水率・クッション値**を測定時刻つきで返す（`D-216`）。

    馬場状態（良・稍重…）の4段階より細かい。金曜午前・土日早朝の測定が日付ごとに並び、前日からの
    変化（雨・散水・コース替わり）が読める。クッション値は芝のみで、12以上が硬め・8-10が標準・
    7未満が軟らかい。含水率は芝・ダートそれぞれ、ゴール前と4コーナー（%）。`date`（YYYY-MM-DD、
    省略可）を渡すと、その日の測定を `target_day` に取り出す（朝の測定が入る前は `None`）。
    **公開情報で市場も見ている**——馬場を読む材料であって、優位の根拠にはならない（`D-119`）。

    断片は直近の開催週ぶんだけ。**返った辞書は `log_prediction` の `track_measure` に渡せる。**
    2ページを取るので約10秒。
    """
    from datetime import date as _date
    try:
        course = course_of(race_id)
        target = _date.fromisoformat(date) if date else None
        return fetch_track_measure(_live_fetcher(), course, target_date=target)
    except ValueError as e:
        return {"error": str(e)}
    except RobotsDisallowed as e:
        return {"error": f"robots.txtにより取得が禁止されています: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"馬場情報の取得に失敗しました（{type(e).__name__}）: {e}"}


@server.tool()
def suggest_exotic_bets(race_id: str, bet_type: str, top_n: int = 5) -> dict:
    """`馬連`/`馬単`/`ワイド`/`3連複`/`3連単`の組み合わせを、`predict_race`の
    単勝勝率からHarville近似で概算し、確率上位`top_n`件を返す（`D-202`）。

    **これは参考情報であり、検証された確率ではない。** UMAGICが直接出力
    するのは単勝勝率のみで、組み合わせ馬券の確率はHarville近似（1着馬を
    確率どおり選び、残りの馬で再正規化した勝率を2着以降の確率として
    再帰適用する）で概算している。`D-153`は同じ近似を複勝市場に適用した
    結果、人気馬の複勝確率を最大10.6ポイント過大評価すると実測した——
    他の券種でも同種の偏りがあると見るのが自然だが、個別には未測定。

    **`log_prediction`はこの戻り値を受け付けない。** `単勝`/`複勝`/`ワイド`
    のみが記録対象で（`D-008`：3連単等は控除率27.5%・超高分散で、現実的な
    標本数では的中率・回収率の検証ができない）、`馬連`/`馬単`/`3連複`/
    `3連単`は**提案はできるが記録・採点はできない**。「提案して当落を見て
    良し悪しを判断する」という使い方はできない——n=1〜数レースの結果は
    実力と分散を区別できないため（`D-008`）。
    """
    if bet_type not in HARVILLE_BET_TYPES:
        return {"error": f"bet_type={bet_type!r} は対象外です。"
                          f"{sorted(HARVILLE_BET_TYPES)} のいずれかを指定してください。"}

    meta_path = PREDICTION_CACHE_DIR / CACHE_META_FILENAME
    if not meta_path.exists():
        return {"error": f"推論キャッシュがありません: {meta_path}。"
                          "先に scripts/build_prediction_cache.py を実行してください。"}

    shutuba = _fetch_shutuba_safe(race_id)
    if isinstance(shutuba, dict):
        return shutuba

    conn = duckdb.connect(":memory:")
    try:
        try:
            rid, _ = _build_overlay_with_pedigree(conn, shutuba)
        except ValueError as e:  # D-184 の重複ガード
            return {"error": str(e),
                    "hint": "既に結果が確定しているレースです。過去レースの成績は "
                            "query_history で引けます。"}
        target_date = shutuba.race["date"]
        out = predict_with_cache(conn, rid, target_date, PREDICTION_CACHE_DIR)
        numbers = conn.execute("SELECT horse_id, number FROM runners WHERE race_id = ?", [rid]).pl()
    finally:
        conn.close()

    win_prob = dict(zip(
        out.join(numbers, on="horse_id", how="inner")["number"].to_list(),
        out.join(numbers, on="horse_id", how="inner")["win_prob"].to_list(),
    ))
    names = {e["number"]: e["horse_name"] for e in shutuba.entries}

    combos = top_combos(win_prob, bet_type, top_n=top_n)
    return {
        "race": {"title": shutuba.race["title"], "date": str(target_date)},
        "bet_type": bet_type,
        "suggestions": [
            {"numbers": list(c.numbers),
             "horse_names": [names.get(n) for n in c.numbers],
             "approx_prob": round(c.prob, 4)}
            for c in combos
        ],
        "caveat": ("Harville近似による参考値。検証済みの確率ではない（D-153が複勝で"
                   "実測した過大評価と同種の偏りが疑われる）。log_predictionでは記録・"
                   "採点できない（D-008/D-202）。当落を見て良し悪しを判断する使い方はできない。"),
    }


@server.tool()
def explain_race(race_id: str, top_k: int = 6) -> dict:
    """`predict_race` と同じレースについて、**各馬のスコアの内訳**を返す
    （`D-192`）。

    LightGBMのSHAP値を169の特徴量列ごとに求め、`F-xxx`（`domain-knowledge.md`
    の特徴量カタログ）単位に合計して、寄与の大きい順に `top_k` 件返す。
    「モデルがなぜこの馬を高く（低く）評価したか」を、人手では計算できない
    量（`F-304` 速度指数・`F-809` キャリア成績率・`F-701` 人気帯で交絡除去
    した騎手の実力など）に分解して見せるためのツール。

    **`contribution` はスコア（softmax前の生margin）のスケールで、
    レース内の相対比較にのみ意味がある。** 確率そのものへの寄与ではない。

    使い方: `predict_race` で全体像を掴み、市場と乖離した馬について
    `explain_race` で理由を見て、その理由が外部情報（追い切り・馬体重・
    当日の馬場等）と整合するかを検証する——という順で使う。
    """
    meta_path = PREDICTION_CACHE_DIR / CACHE_META_FILENAME
    if not meta_path.exists():
        return {"error": f"推論キャッシュがありません: {meta_path}。"
                          "先に scripts/build_prediction_cache.py を実行してください。"}

    shutuba = _fetch_shutuba_safe(race_id)
    if isinstance(shutuba, dict):
        return shutuba

    conn = duckdb.connect(":memory:")
    try:
        try:
            rid, _ = _build_overlay_with_pedigree(conn, shutuba)
        except ValueError as e:  # D-184 の重複ガード。生の例外にせず理由を返す
            return {"error": str(e),
                    "hint": "既に結果が確定しているレースです。過去レースの成績は "
                            "query_history で引けます。"}
        target_date = shutuba.race["date"]
        contrib = explain_with_cache(conn, rid, target_date, PREDICTION_CACHE_DIR, top_k=top_k)
        numbers = conn.execute(
            "SELECT horse_id, number FROM runners WHERE race_id = ?", [rid],
        ).pl()
    finally:
        conn.close()

    names = pl.DataFrame([
        {"number": e["number"], "horse_name": e["horse_name"]} for e in shutuba.entries
    ])
    joined = (contrib.join(numbers, on="horse_id", how="inner")
                     .join(names, on="number", how="left"))

    by_horse: dict[int, dict] = {}
    for r in joined.iter_rows(named=True):
        entry = by_horse.setdefault(
            r["number"], {"number": r["number"], "horse_name": r["horse_name"], "drivers": []},
        )
        entry["drivers"].append({
            "feature": r["family"], "label": r["label"],
            "contribution": round(r["contribution"], 4),
        })

    return {
        "race": {"title": shutuba.race["title"], "date": str(shutuba.race["date"])},
        "horses": [by_horse[k] for k in sorted(by_horse)],
        "note": "contribution はスコア（softmax前）のスケール。レース内の相対比較にのみ意味がある。"
                "特徴量の定義は lookup_doc('F-xxx') で引ける。",
        "caveat": "市場に対する優位は未実証（D-119〜D-190）。内訳が説得的でも賭けの根拠にしないこと。",
    }


@server.tool()
def query_history(sql: str, max_rows: int = 200) -> dict:
    """本番DB（`data/umagic.duckdb`、38,000レース超・54万出走行）に
    **読み取り専用**のSQLを投げる（`D-192`）。

    `SELECT` / `WITH` で始まるクエリのみ受け付ける。接続自体が
    `read_only=True` なので書き込みは物理的にできない（`D-176`/`D-182`
    と同じ設計）。結果は `max_rows` 件で打ち切る。

    主なテーブル:
      races    race_id, date, course, race_number, distance, surface,
               direction, grade, track_condition, weather, n_starters,
               race_class, prize, corner_nos
      runners  race_id, horse_id, number, frame, jockey_id, trainer_id,
               weight_carried, horse_weight, weight_diff, age, sex,
               odds_win, popularity, status, finish_pos, margin,
               time_sec, last_3f, corners, owner_id
      horses / jockeys / trainers / owners   各エンティティのマスタ
      payouts  race_id, bet_type, comb_key, combination, payout, popularity
      odds     race_id, bet_type, comb_key, odds_low, odds_high, as_of
      laps     レースのラップタイム

    **`runners.status` の値は日本語**: `'出走'`（通常。大半がこれ）・
    `'出走取消'`・`'競走除外'`・`'競走中止'`・`'失格'`・`'降着'`。
    成績を集計するときは `status NOT IN ('出走取消','競走除外')` で
    絞るのが既定（`D-073`。この2つは馬券の対象外で確率の正規化にも
    含めない）。**`status='ran'` のような英語の値は存在しない。**

    `races.surface` は `'芝'`/`'ダート'`、`races.grade` は `NULL`
    （無格付。大半がこれ）・`'G1'`/`'G2'`/`'G3'`・`'L'`（リステッド）。
    `races.course` は `'中山'`/`'東京'` 等の日本語の競馬場名。

    **列の値が期待と違うときは、まず `SELECT DISTINCT <列> FROM <表>`
    で実際の値を確認すること**（結果が0件のときの原因の大半がこれ）。

    **このDBは結果が確定した過去レースのみを持つ。** 予測対象の未来の
    レースはここに無い（`predict_race` が出馬表から別途取得する）。
    """
    stripped = sql.lstrip().lstrip("(").lstrip()
    if not re.match(r"(?i)^(select|with)\b", stripped):
        return {"error": "SELECT または WITH で始まるクエリのみ実行できます。"}
    if max_rows < 1 or max_rows > 2000:
        return {"error": "max_rows は 1〜2000 の範囲で指定してください。"}

    conn = duckdb.connect(str(ROOT / "data" / "umagic.duckdb"), read_only=True)
    try:
        df = conn.execute(sql).pl()
    except Exception as e:  # noqa: BLE001 — SQLの誤りをそのままエージェントに返す
        return {"error": f"クエリの実行に失敗しました: {e}"}
    finally:
        conn.close()

    truncated = len(df) > max_rows
    df = df.head(max_rows)
    return {
        "columns": df.columns,
        "rows": [
            {k: (str(v) if not isinstance(v, (int, float, type(None))) else v)
             for k, v in row.items()}
            for row in df.iter_rows(named=True)
        ],
        "n_rows": len(df),
        "truncated": truncated,
    }


@server.tool()
def log_prediction(
    race_id: str, picks: list[dict], agent: str = "selector-v2",
    confidence: str = "", reasoning: str = "", model_probs: dict | None = None,
    market_snapshot: dict | None = None, data_health: dict | None = None,
    track_measure: dict | None = None,
    excluded: list[dict] | None = None, skip_reason: str | None = None,
) -> dict:
    """**発走前に**予想を記録する（`D-195`）。後で採点するために使う。

    `picks` は買い目のリスト。各要素は
    `{"bet_type": "複勝", "horse_numbers": [3], "stake": 1.0, "note": "..."}`。
    `bet_type` は `"単勝"`/`"複勝"`/`"ワイド"` のみ（3連単等は`D-008`により
    検出力が無いため対象外）。`stake` は金額ではなく単位を固定した相対値。

    **結果が既に確定しているレースは拒否する。** 結果を見てから書いた予想は
    検証に使えないため（`D-187` が示した in-sample の罠と同じ）。同じ
    `race_id` × `agent` の重複記録も拒否する（後出しでの差し替え防止）。

    **発走時刻を過ぎた記録も拒否する**（`D-219`）。発走時刻は出馬表から取る。`selector-v2` は、
    出馬表が取れず発走時刻が分からないときも拒否するので、時間をおいて呼び直す。勝率を出した
    推論キャッシュの素性（`model_version`）はサーバーが付け、記録後にiCloud Driveへ写しを取る。

    `agent` は構成の名前。異なる方針のエージェントを比較したいときに分ける。
    `confidence` は自己申告の確信度（`"高"`/`"中"`/`"低"` など）。

    `market_snapshot`（`market_snapshot` ツールの戻り値）と `data_health`（`predict_race` の
    戻り値の `data_health`）は、渡すとそのまま記録に残る（`D-214`）。**記録した時刻のオッズと
    履歴の健全性が残る**ので、複勝・ワイドの発走直前オッズが蓄積され（`Q-018`）、後から
    「履歴が欠けた状態の予測」と「そろった状態の予測」を分けて読める（`D-212`）。
    `track_measure`（`track_measure` ツールの戻り値）も同じく、記録した時点の含水率・クッション値を
    残す（`D-216`）。

    **`agent="selector-v2"` のとき**（`D-218`）は、`market_snapshot` の `candidates["A"]` の馬を、
    買うか `excluded` に入れるかのどちらかにする。`excluded` は
    `[{"number": 2, "reason": "馬体重", "note": "-18kg"}]` で、`reason` は `馬体重`/`枠・コース`/
    `騎手`/`調教・陣営`/`馬場`/`データ不備` のいずれか。見送るときは `picks` を空にして `skip_reason`
    （`候補をすべて除外`/`DBが古い`/`オッズ取得不可`）を渡す。

    **記録しただけでは何も検証されない。** `score_predictions` で採点でき
    るのは結果が確定してからで、`D-008` の規律上、意味のある結論には
    相当数の蓄積が要る。

    **記録時点で馬体重が発表済みかを、サーバー側で機械的に確認する**
    （`D-203`）。未発表のまま記録すると拒否はしないが警告を返す——
    運用ランブック1.2節（馬体重発表前の`predict_race`は暫定、
    `log_prediction`は発表後に行う）に違反した記録だと後から分かる
    ようにするため。エージェントの自己申告（`reasoning`に書くかどうか）
    に頼らない。
    """
    try:
        pick_objs = [
            Pick(bet_type=p["bet_type"], horse_numbers=[int(n) for n in p["horse_numbers"]],
                 stake=float(p.get("stake", 1.0)), note=str(p.get("note", "")))
            for p in picks
        ]
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"picks の形式が不正です: {e}"}

    # D-203: 馬体重が発表済みかを機械的に確認する。取得自体に失敗しても
    # 記録は妨げない——weight_confirmed=None（未確認）のまま記録する
    weight_confirmed: bool | None = None
    shutuba_now = _fetch_shutuba_safe(race_id)
    race_now: dict = {}
    if not isinstance(shutuba_now, dict) and shutuba_now.entries:
        race_now = shutuba_now.race
        weight_confirmed = all(e.get("horse_weight") is not None for e in shutuba_now.entries)

    meta_path = PREDICTION_CACHE_DIR / CACHE_META_FILENAME
    version = model_version(json.loads(meta_path.read_text(encoding="utf-8"))) if meta_path.exists() else None

    conn = duckdb.connect(str(ROOT / "data" / "umagic.duckdb"), read_only=True)
    try:
        race_date = conn.execute(
            "SELECT date FROM races WHERE race_id = ?", [int(race_id)],
        ).fetchone()
        record = PredictionRecord(
            race_id=int(race_id),
            race_date=str(race_date[0] if race_date else race_now.get("date", "")),
            logged_at=now_iso(), agent=agent, picks=pick_objs,
            confidence=confidence, reasoning=reasoning,
            model_probs={str(k): float(v) for k, v in (model_probs or {}).items()},
            weight_confirmed=weight_confirmed,
            market_snapshot=market_snapshot, data_health=data_health,
            track_measure=track_measure,
            excluded=excluded, skip_reason=skip_reason,
            post_at=post_at_iso(race_now), model_version=version,
        )
        append_prediction(record, log_path=ROOT / DEFAULT_LOG_PATH, conn=conn)
    except ValueError as e:
        return {"error": str(e)}
    finally:
        conn.close()

    out = {
        "logged": True, "race_id": int(race_id), "agent": agent,
        "n_picks": len(pick_objs), "weight_confirmed": weight_confirmed,
        "note": "発走前の記録として保存した。結果確定後に score_predictions で採点できる。",
        "backup": try_backup_records(ROOT / "data"),
    }
    if weight_confirmed is False:
        out["warning"] = ("馬体重が未発表の状態で記録された（運用ランブック1.2節違反、"
                           "`D-203`）。f603_unavailableのskewが乗った暫定値に基づく——"
                           "本命としての評価には使わないこと。")
    return out


@server.tool()
def score_agent(agent: str | None = None) -> dict:
    """記録済みの予想のうち、**結果が確定したものだけ**を採点する（`D-195`）。

    券種別・全体の賭け数・回収率・95%信頼区間（レース単位のブートストラップ、
    `D-078`）を返す。取消・除外で返還になった買い目は除く（`n_bets_refunded`、`D-219`）。`agent` を指定するとその構成だけを
    採点する（省略時は全件）。

    `vs_baselines` は、同じレースを機械的に買った場合（1〜3番人気、5番人気以内で
    モデル上位3頭、比の上位3頭。いずれも複勝）との対比較で、信頼区間はレース単位（`D-217`）。
    **成績を報告するときは、回収率だけでなくこの差（`diff`）も必ず示すこと。**
    `exclusions` は、`selector-v2` が外した候補馬と残した候補馬を、同額の複勝で買った場合の
    成績（`D-219`）。外した側の回収率が低ければ、外す判断が得だったことになる。

    **`D-008` の規律を必ず守ること**——単勝回収率の標準誤差は概算
    `4/√n` で、n=240程度でも74%〜126%の範囲は有意差を主張できない。
    少数の結果から「当たった」「この方法は有効だ」と結論しないこと。
    戻り値の `caveat` に現在の n に基づく注意を含めている。
    """
    conn = duckdb.connect(str(ROOT / "data" / "umagic.duckdb"), read_only=True)
    try:
        return score_predictions(conn, log_path=ROOT / DEFAULT_LOG_PATH, agent=agent)
    finally:
        conn.close()


@server.tool()
def list_logged_predictions(agent: str | None = None) -> dict:
    """記録済みの予想を一覧で返す（採点はしない、`D-195`）。"""
    df = list_predictions(log_path=ROOT / DEFAULT_LOG_PATH, agent=agent)
    return {"n": len(df), "predictions": df.to_dicts()}


@server.tool()
def lookup_doc(doc_id: str) -> str:
    """`D-xxx`（決定）・`Q-xxx`（未決事項）・`R-xxx`（要件）・`F-xxx`
    （特徴量カタログ）のいずれかを指定して、対応する項目の全文を1件返す。

    `docs-writing.md` の分離方針どおり、`D-xxx` は「なぜ」（判断の根拠）、
    `R-xxx`/`F-xxx` は「何を」（満たすべきこと・特徴量の定義）を持つ。
    実装の詳細（「どう作るか」）は `read_source` で仕様書（`docs/spec/`）
    やソース本体を直接読むこと。
    """
    prefix = doc_id.split("-")[0].upper()
    cfg = _DOC_CONFIG.get(prefix)
    if not cfg:
        return f"未対応のID接頭辞です: {prefix!r}（D/Q/R/F に対応）"
    path, level = cfg
    hashes = "#" * level
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"^{hashes} {re.escape(doc_id)}\b.*?(?=^#{{1,{level}}} |\Z)", text, re.S | re.M,
    )
    if not m:
        return f"{doc_id} は {path.name} に見つかりませんでした。"
    return m.group(0).strip()


@server.tool()
def search_docs(query: str, doc: str | None = None, max_results: int = 10) -> list[dict]:
    """`decisions.md`/`open-questions.md`/`requirements.md`/
    `domain-knowledge.md` をキーワード横断検索する。

    `doc` を `"D"`/`"Q"`/`"R"`/`"F"` のいずれかに絞ると、そのファイルだけ
    検索する（省略時は4ファイル全部）。ヒットした項目の見出しと冒頭を
    返す——本文全体は `lookup_doc` で取る。
    """
    targets = [_DOC_CONFIG[doc.upper()]] if doc else list(_DOC_CONFIG.values())
    hits = []
    for path, level in targets:
        hashes = "#" * level
        text = path.read_text(encoding="utf-8")
        entries = re.split(rf"(?=^{hashes} [A-Z]-\d)", text, flags=re.M)
        for entry in entries:
            if not re.match(rf"^{hashes} [A-Z]-\d", entry):
                continue
            if query not in entry:
                continue
            header = entry.splitlines()[0]
            hm = re.match(rf"^{hashes} ([A-Z]-\d+)\s*(.*)$", header)
            snippet = entry[len(header):].strip()[:300]
            hits.append({"id": hm.group(1), "title": hm.group(2), "file": path.name, "snippet": snippet})
            if len(hits) >= max_results:
                return hits
    return hits


def _resolve_readable(path: str) -> Path | None:
    target = (ROOT / path).resolve()
    if not any(target == r or r in target.parents for r in _READABLE_ROOTS):
        return None
    return target


@server.tool()
def list_source_files(subdir: str = "src/umagic") -> list[str]:
    """`src/umagic/` または `docs/` 配下の `.py`/`.md` ファイル一覧を返す
    （`read_source` に渡すパスを探すのに使う）。`subdir` はリポジトリルート
    からの相対パス（例: `"src/umagic/features"`、`"docs/spec"`）。"""
    target = _resolve_readable(subdir)
    if target is None or not target.is_dir():
        return []
    return sorted(
        str(p.relative_to(ROOT)) for p in target.rglob("*")
        if p.is_file() and p.suffix in (".py", ".md")
    )


@server.tool()
def read_source(path: str) -> str:
    """`src/umagic/` または `docs/` 配下の `.py`/`.md` ファイルの中身を
    そのまま返す。`path` はリポジトリルートからの相対パス
    （例: `"src/umagic/features/f304.py"`、`"docs/spec/007-stage2-ranker.md"`）。
    範囲外のパスやこの2拡張子以外は拒否する。"""
    target = _resolve_readable(path)
    if target is None:
        return "許可されていないパスです。src/umagic/ または docs/ 配下のみ読めます。"
    if not target.is_file():
        return f"ファイルが見つかりません: {path}"
    if target.suffix not in (".py", ".md"):
        return "対応していない拡張子です（.py/.md のみ）。"
    return target.read_text(encoding="utf-8")


if __name__ == "__main__":
    server.run()
