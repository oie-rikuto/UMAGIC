"""発走前のオッズを、時刻つきの1つのスナップショットにする（`D-214`）。

Yahoo!スポーツ競馬のオッズページ（単勝・複勝、ワイド）は、サーバー側で描画された
静的HTMLで取れる。これまで、エージェントは `WebFetch` で手作業のたびに取っていて、
(1) 取った時刻が記録に残らず、(2) 市場確率の計算が毎回手作業で、(3) 複勝・ワイドの
発走直前オッズが蓄積されなかった（`Q-018`: 複勝・ワイドの過去オッズは取れない）。
**主評価券種の検証に必要な複勝・ワイドのオッズは、今から自前で貯める以外に手が無い。**

Yahooの10桁IDは、netkeibaの12桁の `race_id` から先頭の `20` を除いたもの。
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))

ODDS_BASE = "https://sports.yahoo.co.jp/keiba/race/odds"


def yahoo_id(race_id: str | int) -> str:
    """netkeibaの12桁 `race_id` → Yahooの10桁ID（先頭の `20` を除く）。"""
    s = str(race_id)
    if len(s) != 12 or not s.startswith("20"):
        raise ValueError(f"race_id は '20' で始まる12桁です（受け取った値: {race_id!r}）")
    return s[2:]


def odds_url(race_id: str | int, kind: str) -> str:
    """`kind` は `"tfw"`（単勝・複勝）か `"wide"`（ワイド）。人気順に並べて取る。"""
    return f"{ODDS_BASE}/{kind}/{yahoo_id(race_id)}?ninki=1"


def _text(cell_html: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<.*?>", " ", cell_html))).strip()


def _range(s: str) -> tuple[float, float] | None:
    """「1.3 - 1.7」→ (1.3, 1.7)。1つだけなら (x, x)。数字でなければ `None`（取消など）。"""
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) == 1:
        return float(nums[0]), float(nums[0])
    if len(nums) == 2:
        return float(nums[0]), float(nums[1])
    return None


def _tables(page_html: str) -> list[list[list[str]]]:
    out = []
    for tb in re.findall(r"<table[^>]*>(.*?)</table>", page_html, re.S):
        rows = []
        for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
            rows.append([_text(x) for x in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)])
        out.append(rows)
    return out


def parse_win_place(page_html: str) -> list[dict]:
    """単勝・複勝ページの1つ目の表（人気・枠番・馬番・馬名・単勝・複勝）を読む。

    複勝は幅のある値（「1.3 - 1.7」）で、`place_low`・`place_high` に分ける。
    """
    for rows in _tables(page_html):
        if not rows or rows[0][:6] != ["人気", "枠番", "馬番", "馬名", "単勝", "複勝"]:
            continue
        out = []
        for r in rows[1:]:
            if len(r) < 6 or not r[2].isdigit():
                continue
            place = _range(r[5])
            win = _range(r[4])
            out.append({
                "number": int(r[2]), "horse_name": r[3],
                "popularity": int(r[0]) if r[0].isdigit() else None,
                "win_odds": win[0] if win else None,
                "place_low": place[0] if place else None,
                "place_high": place[1] if place else None,
            })
        return out
    return []


def parse_pair_odds(page_html: str) -> list[dict]:
    """ワイドなどの組み合わせ表（人気・馬番・オッズ）を、全ての表から集めて読む。"""
    out = []
    for rows in _tables(page_html):
        if not rows or rows[0][:3] != ["人気", "馬番", "オッズ"]:
            continue
        for r in rows[1:]:
            if len(r) < 3:
                continue
            nums = re.findall(r"\d+", r[1])
            odds = _range(r[2])
            if len(nums) != 2 or odds is None:
                continue
            out.append({
                "pair": [int(nums[0]), int(nums[1])],
                "popularity": int(r[0]) if r[0].isdigit() else None,
                "odds_low": odds[0], "odds_high": odds[1],
            })
    return out


def market_probs(win_odds: dict[int, float]) -> dict[int, float]:
    """`normalize(1/単勝オッズ)`（`D-002` の市場確率の定義）。"""
    inv = {n: 1.0 / o for n, o in win_odds.items() if o and o > 0}
    total = sum(inv.values())
    return {n: v / total for n, v in inv.items()} if total else {}


def rule_candidates(horses: list[dict]) -> dict[str, list[int]]:
    """`selector-v2` の候補馬を固定ルールで選ぶ（`D-218`）。数値を変えるときは別のエージェント名にする。

    A（堅め）: 5番人気以内のうち、モデル確率の上位3頭
    B（穴狙い）: モデル確率3%以上のうち、比（モデル÷市場）の上位3頭（`D-213` の規則と同じ）
    """
    known = [h for h in horses if h.get("model_prob") is not None and h.get("ratio") is not None]
    a = sorted((h for h in known if (h.get("popularity") or 99) <= 5),
               key=lambda h: (-h["model_prob"], h["number"]))
    b = sorted((h for h in known if h["model_prob"] >= 0.03),
               key=lambda h: (-h["ratio"], h["number"]))
    return {"A": [h["number"] for h in a[:3]], "B": [h["number"] for h in b[:3]]}


def build_snapshot(
    race_id: str | int, tfw_html: str, wide_html: str, *,
    model_probs: dict[int, float] | None = None, now: datetime | None = None,
) -> dict:
    """2つのページから、時刻つきのスナップショットを作る。

    `model_probs`（馬番→勝率）を渡すと、馬ごとに比（モデル÷市場）と、`selector-v2` の
    候補馬（`candidates`、`D-218`）も付ける。
    **オッズは取った時刻のもの**——`log_prediction` に渡して、予測を記録した時刻と揃える。
    """
    horses = parse_win_place(tfw_html)
    mk = market_probs({h["number"]: h["win_odds"] for h in horses if h["win_odds"]})
    for h in horses:
        p = mk.get(h["number"])
        h["market_prob"] = round(p, 4) if p is not None else None
        if model_probs is not None and p:
            m = model_probs.get(h["number"])
            h["model_prob"] = round(m, 4) if m is not None else None
            h["ratio"] = round(m / p, 2) if m is not None else None
    t = (now or datetime.now(JST)).astimezone(JST)
    snap = {
        "race_id": int(race_id),
        "fetched_at": t.isoformat(timespec="seconds"),
        "source": "Yahoo!スポーツ競馬（中間オッズ。締切までに動く）",
        "horses": horses,
        "wide": parse_pair_odds(wide_html),
        "overround_note": "market_prob は normalize(1/単勝オッズ)。控除率を除いた確率ではなく、合計を1にしただけの値",
    }
    if model_probs is not None:
        snap["candidates"] = rule_candidates(horses)
    return snap


def fetch_snapshot(fetcher, race_id: str | int, *, model_probs: dict[int, float] | None = None) -> dict:
    """単勝・複勝とワイドの2ページを取得して、スナップショットにする。**キャッシュしない**。"""
    pages = {}
    for kind in ("tfw", "wide"):
        page = fetcher.get(odds_url(race_id, kind), source="yahoo_keiba", page_kind=f"yahoo_{kind}",
                           source_key=str(race_id), bypass_cache=True)
        pages[kind] = page.body.decode("utf-8", "replace")
    return build_snapshot(race_id, pages["tfw"], pages["wide"], model_probs=model_probs)
