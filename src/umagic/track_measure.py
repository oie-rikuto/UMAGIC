"""JRA公式の馬場情報（含水率・クッション値）を、時刻つきで取る（`D-216`）。

馬場の傷み・硬さは当日の馬場状態（良・稍重…）の4段階より細かい。これまでエージェントは「当日の馬場傾向
（含水率）」をWeb検索で探していて、確実に取れなかった。JRAの馬場情報ページは、中身を2つの静的な
HTML断片（`_data_cushion.html`・`_data_moist.html`）から読み込んでいる。`robots.txt` は全許可。

**含水率・クッション値は公開情報で、市場も見ている。** これ自体が市場に対する優位になるとは限らない
（`D-002`・`D-119`）。馬場状態を細かく読む材料と、馬場差の推定を直すときの物理的な測定値（`D-114`）の
候補として貯める。

測定は、含水率が金曜は午前・土日は早朝、クッション値も同じ時間帯（いずれも発走前）。
断片は**直近の開催週ぶんだけ**を持つ（過去の週は `archive/` のPDF）。
"""

from __future__ import annotations

import html
import re
from datetime import date, datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))

BASE = "https://www.jra.go.jp/keiba/baba"
CUSHION_URL = f"{BASE}/_data_cushion.html"
MOIST_URL = f"{BASE}/_data_moist.html"

# netkeibaのrace_id（YYYY + 場コード2桁 + …）の場コード → 開催場
PLACE_CODES = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}

# `data-condition`（含水率の表の見出しの色分け）が指す馬場状態の目安
_CONDITION = {"hard": "良", "wet": "稍重", "soft": "重", "heavy": "不良"}

_TIME_RE = re.compile(r"(\d+)月(\d+)日（(.)曜）(\d+)時(\d+)分")
_VENUE_SPLIT = re.compile(r'<div id="rc[A-Z]" title="([^"]+)">')


def course_of(race_id: str | int) -> str:
    """netkeibaの12桁 `race_id` から開催場を引く。"""
    s = str(race_id)
    if len(s) != 12 or s[4:6] not in PLACE_CODES:
        raise ValueError(f"race_id の場コードを読めません: {race_id!r}")
    return PLACE_CODES[s[4:6]]


def cushion_label(value: float) -> str:
    """JRAの表（クッション値とクッション性の関係性）。12以上 硬め / 10-12 やや硬め / 8-10 標準 /
    7-8 やや軟らか / 7未満 軟らか。"""
    if value >= 12:
        return "硬め"
    if value >= 10:
        return "やや硬め"
    if value >= 8:
        return "標準"
    if value >= 7:
        return "やや軟らか"
    return "軟らか"


def _text(s: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<.*?>", " ", s))).strip()


def _split_venues(fragment: str) -> dict[str, str]:
    """`<div id="rcA" title="中山">…` の区切りごとに、開催場 → 中身。"""
    parts = _VENUE_SPLIT.split(fragment)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _when(label: str, ref: date) -> tuple[date, str] | None:
    """「12月13日（日曜）7時00分」→ (日付, "07:00")。年は無いので、`ref`（対象日）に近い年を採る。"""
    m = _TIME_RE.search(label)
    if not m:
        return None
    month, day, hour, minute = int(m[1]), int(m[2]), int(m[4]), int(m[5])
    for year in (ref.year, ref.year - 1, ref.year + 1):
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if -30 <= (d - ref).days <= 60:  # 直近の開催週。年またぎ（12月→1月）も拾う
            return d, f"{hour:02d}:{minute:02d}"
    return None


def parse_cushion(fragment: str, ref: date) -> dict[str, dict[date, dict]]:
    """クッション値の断片 → {開催場: {日付: {time, value, label}}}。同じ日に複数あれば新しい測定を採る。"""
    out: dict[str, dict[date, dict]] = {}
    for venue, body in _split_venues(fragment).items():
        days: dict[date, dict] = {}
        for t, v in re.findall(
                r'<div class="time">(.*?)</div>\s*<div class="cushion">\s*([\d.]+)\s*</div>', body, re.S):
            when = _when(_text(t), ref)
            if when is None:
                continue
            d, hhmm = when
            value = float(v)
            if d not in days or hhmm > days[d]["time"]:
                days[d] = {"time": hhmm, "value": value, "label": cushion_label(value)}
        out[venue] = days
    return out


def _moist_course(body: str, cls: str) -> dict | None:
    m = re.search(rf'<div class="{cls}">(.*?)</div>', body, re.S)
    if not m:
        return None
    vals = {}
    for key, name in (("mg", "goal"), ("m4c", "corner4")):
        mm = re.search(rf'<span class="{key}"(?: data-condition="(\w+)")?[^>]*>\s*([\d.]+)\s*</span>', m.group(1))
        if mm:
            vals[name] = float(mm.group(2))
            vals[f"{name}_hint"] = _CONDITION.get(mm.group(1) or "")
    return vals or None


def parse_moisture(fragment: str, ref: date) -> dict[str, dict[date, dict]]:
    """含水率の断片 → {開催場: {日付: {time, turf, dirt, note}}}。turf・dirt は
    `{goal, goal_hint, corner4, corner4_hint}`（hint は馬場状態の目安: 良・稍重・重・不良）。"""
    out: dict[str, dict[date, dict]] = {}
    for venue, body in _split_venues(fragment).items():
        days: dict[date, dict] = {}
        for chunk in body.split('<div class="unit">')[1:]:
            tm = re.search(r'<div class="time">(.*?)</div>', chunk, re.S)
            when = _when(_text(tm.group(1)), ref) if tm else None
            if when is None:
                continue
            d, hhmm = when
            note = re.search(r'<li>\s*(注記[^<]*)</li>', chunk)
            rec = {"time": hhmm, "turf": _moist_course(chunk, "turf"), "dirt": _moist_course(chunk, "dirt"),
                   "note": _text(note.group(1)) if note else None}
            if d not in days or hhmm > days[d]["time"]:
                days[d] = rec
        out[venue] = days
    return out


def build_track_measure(
    course: str, cushion_html: str, moist_html: str, *,
    target_date: date | None = None, now: datetime | None = None,
) -> dict:
    """2つの断片から、`course`（開催場）の測定を日付の新しい順にまとめる。

    `target_date` を渡すと、その日の測定を `target_day` に取り出す（発走前の朝の測定が入っていれば、
    それが当日の馬場を表す。無ければ `None`——前日までの測定しか無い）。
    """
    t = (now or datetime.now(JST)).astimezone(JST)
    ref = target_date or t.date()
    cushion = parse_cushion(cushion_html, ref)
    moist = parse_moisture(moist_html, ref)
    venues = sorted(set(cushion) | set(moist))
    if course not in venues:
        return {"course": course, "available": False, "fetched_at": t.isoformat(timespec="seconds"),
                "venues_available": venues,
                "note": "この開催場の測定が、馬場情報の断片に無い（開催週ではない、または更新前）"}
    days = sorted(set(cushion.get(course, {})) | set(moist.get(course, {})), reverse=True)
    measurements = []
    for d in days:
        measurements.append({
            "date": d.isoformat(), "weekday": "月火水木金土日"[d.weekday()],
            "cushion": cushion.get(course, {}).get(d),
            "moisture": moist.get(course, {}).get(d),
        })
    target_day = next((m for m in measurements if target_date and m["date"] == target_date.isoformat()), None)
    return {
        "course": course, "available": True, "fetched_at": t.isoformat(timespec="seconds"),
        "source": "JRA 馬場情報（含水率・クッション値）。測定は金曜午前・土日早朝",
        "target_day": target_day,
        "measurements": measurements,
        "note": ("クッション値は芝のみ（12以上 硬め / 10-12 やや硬め / 8-10 標準 / 7-8 やや軟らか / 7未満 軟らか）。"
                 "含水率は%で、hint は含水率の表が指す馬場状態の目安（場・コースごとに閾値が違う）。"
                 "公開情報で市場も見ている。前日からの変化（雨・散水・コース替わり）を読むのに使う"),
    }


def fetch_track_measure(fetcher, course: str, *, target_date: date | None = None) -> dict:
    """2つの断片を取得して `build_track_measure` に渡す。**キャッシュしない**（測定のたびに更新される）。"""
    pages = {}
    for kind, url in (("cushion", CUSHION_URL), ("moist", MOIST_URL)):
        page = fetcher.get(url, source="jra_baba", page_kind=f"jra_baba_{kind}", source_key=course,
                           bypass_cache=True)
        pages[kind] = page.body.decode("cp932", errors="replace")
    return build_track_measure(course, pages["cushion"], pages["moist"], target_date=target_date)
