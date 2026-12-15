"""出走馬ごとの補助情報（`D-214`）。

予測は本番DBの履歴だけを見るので、**DBに無い走**（地方・海外、取り込み漏れ）は
モデルに見えない。`D-212` の不具合も、地方交流重賞を勝ち続けてきた馬を
「JRA最終出走が1年8か月前」と見ていた例（ミッキーファイト）も、同じ種類の盲点だった。
ここでは次の3つを、エージェントが毎レース確認できる形で用意する。

    compute_data_health   DBから見た履歴の健全性（履歴走数・最終出走日・取り込みの遅れ）
    parse_horse_results   netkeibaの馬ページ（全走成績。地方・海外を含む）の解析
    parse_oikiri          netkeibaの調教ページ（馬ごとの評価の一言と記号）の解析

ネットワークを使うのは呼び出し側（`LocalCacheFetcher`）で、このモジュールは純粋な
解析と集計だけを持つ。
"""

from __future__ import annotations

import html
import re
from datetime import date, datetime, timedelta

import duckdb

# DBの `runners.status` のうち、実際に走った行（`quality.py` の頭数検査と同じ）
RAN_STATUSES = ("出走", "降着", "競走中止", "失格")

# 取り込みが「前の週末までの結果」を含んでいるべき日数。有馬記念（日曜）なら、
# 前の日曜（7日前）の結果が入っている必要がある。余裕を2日見て9日にする
DB_STALE_DAYS = 9

# 地方競馬場（馬ページの「開催」列に会場名だけが出る）。JRAは「4中京2」のように
# 回・会場・日目が並ぶので、数字を含むかどうかで見分けられる
NAR_VENUES = frozenset({
    "門別", "旭川", "帯広", "盛岡", "水沢", "浦和", "船橋", "大井", "川崎", "金沢", "笠松",
    "名古屋", "園田", "姫路", "福山", "高知", "佐賀", "荒尾", "中津", "宇都宮", "足利", "高崎",
    "上山", "三条", "益田", "紀三井寺", "札幌(地)",
})

_JRA_VENUE_RE = re.compile(r"^\d+\D+\d+$")
_GRADE_RE = re.compile(r"\((GIII|GII|GI|JpnIII|JpnII|JpnI|L|OP)\)")
_GRADE_MAP = {"GI": "G1", "GII": "G2", "GIII": "G3", "JpnI": "Jpn1", "JpnII": "Jpn2", "JpnIII": "Jpn3"}
_STAKES_GRADES = frozenset({"G1", "G2", "G3", "Jpn1", "Jpn2", "Jpn3"})


def _text(cell_html: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<.*?>", " ", cell_html))).strip()


def _norm_header(s: str) -> str:
    """ヘッダの空白を除く（「着 順」「馬 場」のように途中に空白が入る）。"""
    return re.sub(r"\s+", "", s)


def classify_venue(raw: str) -> str:
    """馬ページの「開催」列を `"JRA"` / `"地方"` / `"海外"` に分ける。"""
    raw = raw.strip()
    if _JRA_VENUE_RE.match(raw):
        return "JRA"
    if raw in NAR_VENUES:
        return "地方"
    return "海外"


def _to_int(s: str) -> int | None:
    m = re.fullmatch(r"\d+", s.strip())
    return int(m.group(0)) if m else None


def _to_float(s: str) -> float | None:
    m = re.fullmatch(r"\d+(?:\.\d+)?", s.strip())
    return float(m.group(0)) if m else None


def parse_horse_results(page_html: str) -> list[dict]:
    """馬ページ（`/horse/result/<id>/`）の成績表を、新しい順の行のリストにする。

    地方・海外の走を含む。成績表が無いとき（ページ構造の想定外）は空のリスト。
    """
    m = re.search(r'<table[^>]*class="db_h_race_results[^"]*"[^>]*>(.*?)</table>', page_html, re.S)
    if not m:
        return []
    rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S)
    if len(rows_html) < 2:
        return []
    header = [_norm_header(_text(x)) for x in re.findall(r"<th[^>]*>(.*?)</th>", rows_html[0], re.S)]
    idx = {name: i for i, name in enumerate(header)}

    def cell(cells: list[str], name: str) -> str:
        i = idx.get(name)
        return _text(cells[i]) if i is not None and i < len(cells) else ""

    out: list[dict] = []
    for r in rows_html[1:]:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        if len(cells) < 12:
            continue
        d = re.fullmatch(r"(\d{4})/(\d{2})/(\d{2})", cell(cells, "日付"))
        if not d:
            continue
        venue_raw = cell(cells, "開催")
        race_name = cell(cells, "レース名")
        g = _GRADE_RE.search(race_name)
        finish_raw = cell(cells, "着順")
        out.append({
            "date": f"{d.group(1)}-{d.group(2)}-{d.group(3)}",
            "venue": venue_raw,
            "venue_class": classify_venue(venue_raw),
            "race_name": race_name,
            "grade": _GRADE_MAP.get(g.group(1), g.group(1)) if g else None,
            "n_runners": _to_int(cell(cells, "頭数")),
            "popularity": _to_int(cell(cells, "人気")),
            "odds": _to_float(cell(cells, "オッズ")),
            # 数字でない着順は中止・除外・取消など（そのまま残す）
            "finish": _to_int(finish_raw) if _to_int(finish_raw) is not None else (finish_raw or None),
            "jockey": cell(cells, "騎手"),
            "course": cell(cells, "距離"),
            "condition": cell(cells, "馬場"),
            "time": cell(cells, "タイム"),
            "last_3f": _to_float(cell(cells, "上り")),
            "horse_weight": cell(cells, "馬体重"),
        })
    out.sort(key=lambda x: x["date"], reverse=True)
    return out


def parse_oikiri(page_html: str) -> dict[int, dict]:
    """調教ページ（`oikiri.html?race_id=`）の表を、馬番→評価に変える。

    取れるのは馬ごとの評価の一言（「好気配」など）とランク記号（A〜D）だけで、
    追い切りの時計は載っていない。
    """
    m = re.search(r'<table[^>]*OikiriTable[^>]*>(.*?)</table>', page_html, re.S)
    if not m:
        return {}
    out: dict[int, dict] = {}
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S)[1:]:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        if len(cells) < 6:
            continue
        number = _to_int(_text(cells[1]))
        if number is None:
            continue
        out[number] = {"comment": _text(cells[4]), "rank": _text(cells[5])}
    return out


def summarize_horse_form(
    rows: list[dict], target_date: date, db_last_start: date | None, last_n: int = 5,
    db_n_starts: int = 0,
) -> dict:
    """成績表の行を、予想に使う形にまとめる。

    `db_last_start` はDB上の、その馬の最終出走日（`compute_data_health` の結果）。
    **馬ページにあるJRAの走で、DBの最終出走日より後のもの**は、DBの取り込み漏れ
    （`D-212`）か取り込みの遅れで、モデルが見ていない走を意味する。
    """
    before = [x for x in rows if x["date"] < target_date.isoformat()]
    year_ago = (target_date - timedelta(days=365)).isoformat()
    non_jra_12m = [x for x in before if x["venue_class"] != "JRA" and x["date"] >= year_ago]
    stakes_wins_24m = [
        x for x in before
        if x["finish"] == 1 and x["grade"] in _STAKES_GRADES
        and x["date"] >= (target_date - timedelta(days=730)).isoformat()
    ]
    jra_missing = [
        x for x in before
        if x["venue_class"] == "JRA" and (db_last_start is None or x["date"] > db_last_start.isoformat())
    ]
    return {
        # DBに履歴がある馬なのに、馬ページから1走も読めなかったときは、ページ構造の変更を疑う。
        # 何も言わずに空の履歴を返すと、`D-212` と同じ種類の静かな劣化になる
        "parse_suspect": bool(not rows and db_n_starts > 0),
        "recent": before[:last_n],
        "n_starts_total": len(before),
        "n_non_jra_12m": len(non_jra_12m),
        "non_jra_12m_wins": sum(1 for x in non_jra_12m if x["finish"] == 1),
        "stakes_wins_24m": [
            {"date": x["date"], "venue": x["venue"], "race_name": x["race_name"]} for x in stakes_wins_24m
        ],
        "jra_starts_missing_from_db": [
            {"date": x["date"], "race_name": x["race_name"], "finish": x["finish"]} for x in jra_missing
        ],
        "last_start_any": before[0]["date"] if before else None,
    }


def compute_data_health(
    conn: duckdb.DuckDBPyConnection, race_id: int, target_date: date,
) -> dict:
    """予測に使う履歴が、DB上でどれだけそろっているかを返す（`D-212`・`D-214`）。

    `conn` は `build_overlay` を通した接続（本番DB ∪ 対象レース）。履歴は対象日より前の
    走だけを数える。**履歴ゼロは、デビュー前の馬なら正常**で、取り込みの欠損とは
    見分けられない——年齢と合わせて読むこと。
    """
    statuses = ", ".join(f"'{s}'" for s in RAN_STATUSES)
    # 対象日より前の、実際に走った行だけを履歴とする
    horses = conn.execute(
        f"""
        SELECT t.number, t.age, COUNT(h.race_id) AS n_prior, MAX(h.date) AS last_start
        FROM runners t
        LEFT JOIN (
            SELECT ru.horse_id, ru.race_id, ra.date
            FROM runners ru JOIN races ra ON ra.race_id = ru.race_id
            WHERE ru.status IN ({statuses}) AND ra.date < ?
        ) h ON h.horse_id = t.horse_id AND h.race_id <> t.race_id
        WHERE t.race_id = ?
        GROUP BY t.number, t.age
        ORDER BY t.number
        """,
        [target_date, race_id],
    ).fetchall()
    db_latest = conn.execute(
        "SELECT MAX(date) FROM races WHERE date < ? AND race_id <> ?", [target_date, race_id],
    ).fetchone()[0]

    per_horse = []
    for number, age, n_prior, last_start in horses:
        per_horse.append({
            "number": int(number), "age": int(age) if age is not None else None,
            "n_prior_starts": int(n_prior),
            "last_start_date": str(last_start) if last_start else None,
            "days_since_last_start": (target_date - last_start).days if last_start else None,
        })
    days_behind = (target_date - db_latest).days if db_latest else None
    zero = [h["number"] for h in per_horse if h["n_prior_starts"] == 0]
    # 血統（父・母父）が空の馬。モデルは `sire_id`/`damsire_id` と種牡馬の条件別成績を使うので、
    # 空のままだと2歳・3歳の勝率は血統の情報なしで出る（`Q-052`・`D-215`）
    pedigree_missing = [
        int(n) for (n,) in conn.execute(
            """
            SELECT t.number FROM runners t JOIN horses h ON h.horse_id = t.horse_id
            WHERE t.race_id = ? AND h.sire_id IS NULL ORDER BY t.number
            """,
            [race_id],
        ).fetchall()
    ]
    return {
        "db_latest_race_date": str(db_latest) if db_latest else None,
        "db_days_behind": days_behind,
        "db_stale": bool(days_behind is not None and days_behind > DB_STALE_DAYS),
        "zero_history_numbers": zero,
        "zero_history_non_debut_age_numbers": [
            h["number"] for h in per_horse if h["n_prior_starts"] == 0 and (h["age"] or 0) >= 3
        ],
        "pedigree_missing_numbers": pedigree_missing,
        "horses": per_horse,
        "note": ("履歴ゼロは、デビュー前の馬なら正常。3歳以上でゼロの馬は、地方・海外の経験馬か取り込み漏れ。"
                 "db_stale が真のときは、直近の週末の結果がDBに入っておらず、全馬の履歴が古い。"
                 "pedigree_missing_numbers の馬は血統（父・母父）を取れておらず、勝率は血統の情報なしで出ている"),
    }


def parse_iso(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def fetch_horse_rows(fetcher, horse_key: str) -> list[dict]:
    """馬ページ（`/horse/result/<id>/`）を取得して成績表を読む。**キャッシュしない**——
    レースのたびに中身が変わるため（`bypass_cache`）。`fetcher` は `LocalCacheFetcher`。"""
    page = fetcher.get(
        f"https://db.netkeiba.com/horse/result/{horse_key}/", source="netkeiba_jra",
        page_kind="horse_result", source_key=horse_key, bypass_cache=True)
    return parse_horse_results(page.body.decode("utf-8", "replace"))


def fetch_training(fetcher, race_id: str | int) -> dict[int, dict]:
    """調教ページ（`oikiri.html?race_id=`）を取得して、馬番→評価を返す。**キャッシュしない**。"""
    page = fetcher.get(
        f"https://race.netkeiba.com/race/oikiri.html?race_id={race_id}", source="netkeiba_jra",
        page_kind="oikiri", source_key=str(race_id), bypass_cache=True)
    return parse_oikiri(page.body.decode("utf-8", "replace"))
