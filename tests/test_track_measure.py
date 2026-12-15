"""`track_measure`（`D-216`）: JRA馬場情報の含水率・クッション値の断片を読む。

断片の構造は、2026-12-15に取得した実物（`/keiba/baba/_data_cushion.html`・`_data_moist.html`）に合わせてある。
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from umagic.track_measure import (
    build_track_measure,
    course_of,
    cushion_label,
    fetch_track_measure,
    parse_cushion,
    parse_moisture,
)

CUSHION = """<div id="cushion_data_list">
<div id="rcA" title="中山">
<div class="unit">
<div class="time">12月13日（日曜）7時00分</div>
<div class="cushion">9.4</div>
</div>
<div class="unit">
<div class="time">12月12日（土曜）7時30分</div>
<div class="cushion">9.6</div>
</div>
<div class="unit">
<div class="time">12月11日（金曜）10時30分</div>
<div class="cushion">8.9</div>
</div>
</div><!-- /[#rcA] -->
<div id="rcB" title="阪神">
<div class="unit">
<div class="time">12月13日（日曜）7時30分</div>
<div class="cushion">9.2</div>
</div>
</div>
</div>"""


def _moist_unit(time_label, turf, dirt, note="注記：特になし"):
    def course(cls, v):
        mg, c4, cond = v
        return (f'<div class="{cls}"><span class="mg" data-condition="{cond}">{mg}</span>'
                f'<span class="m4c" data-condition="{cond}">{c4}</span></div>')
    return (f'<div class="unit"><div class="time">{time_label}</div>{course("turf", turf)}{course("dirt", dirt)}'
            f'<ul class="note_list narrow mt10 moist_caution"><li>{note}</li></ul></div>')


MOIST = (
    '<div id="moist_data_list"><div id="rcA" title="中山">'
    + _moist_unit("12月13日（日曜）6時00分", (11.1, 13.8, "hard"), (8.4, 10.9, "wet"))
    + _moist_unit("12月12日（土曜）4時30分", (11.1, 13.1, "hard"), (10.1, 11.9, "soft"))
    + '</div><div id="rcB" title="阪神">'
    + _moist_unit("12月13日（日曜）5時30分", (14.3, 13.8, "hard"), (7.1, 7.2, "hard"), note="注記：散水あり")
    + "</div></div>"
)

REF = date(2026, 12, 13)


@pytest.mark.parametrize("v,label", [
    (12.0, "硬め"), (13.1, "硬め"), (11.9, "やや硬め"), (10.0, "やや硬め"),
    (9.9, "標準"), (8.0, "標準"), (7.9, "やや軟らか"), (7.0, "やや軟らか"), (6.9, "軟らか"),
])
def test_cushion_label_boundaries(v, label):
    assert cushion_label(v) == label


def test_course_of_race_id():
    assert course_of("202606050811") == "中山" and course_of(202609050411) == "阪神"
    with pytest.raises(ValueError):
        course_of("202699050411")
    with pytest.raises(ValueError):
        course_of("123")


def test_parse_cushion_by_venue_and_date():
    got = parse_cushion(CUSHION, REF)
    assert set(got) == {"中山", "阪神"}
    assert got["中山"][date(2026, 12, 13)] == {"time": "07:00", "value": 9.4, "label": "標準"}
    assert got["中山"][date(2026, 12, 11)]["time"] == "10:30"
    assert got["阪神"][date(2026, 12, 13)]["value"] == 9.2


def test_parse_moisture_turf_dirt_and_hints():
    got = parse_moisture(MOIST, REF)
    d = got["中山"][date(2026, 12, 13)]
    assert d["time"] == "06:00"
    assert d["turf"] == {"goal": 11.1, "goal_hint": "良", "corner4": 13.8, "corner4_hint": "良"}
    assert d["dirt"]["goal"] == 8.4 and d["dirt"]["goal_hint"] == "稍重"
    assert got["中山"][date(2026, 12, 12)]["dirt"]["goal_hint"] == "重"
    assert got["阪神"][date(2026, 12, 13)]["note"] == "注記：散水あり"


def test_build_picks_target_day_and_orders_newest_first():
    r = build_track_measure("中山", CUSHION, MOIST, target_date=REF,
                            now=datetime(2026, 12, 13, 8, 0, tzinfo=timezone.utc))
    assert r["available"] is True
    assert [m["date"] for m in r["measurements"]] == ["2026-12-13", "2026-12-12", "2026-12-11"]
    assert r["target_day"]["cushion"]["value"] == 9.4 and r["target_day"]["moisture"]["turf"]["goal"] == 11.1
    # 金曜はクッション値だけ（含水率の断片に無い日）でも載る
    assert r["measurements"][2]["moisture"] is None and r["measurements"][2]["cushion"]["value"] == 8.9


def test_build_target_day_is_none_when_not_measured_yet():
    """当日の朝の測定がまだ無いとき。前日までの測定しか無いことが分かるように None にする。"""
    r = build_track_measure("中山", CUSHION, MOIST, target_date=date(2026, 12, 14))
    assert r["available"] is True and r["target_day"] is None


def test_build_unavailable_venue_lists_what_exists():
    r = build_track_measure("東京", CUSHION, MOIST, target_date=REF)
    assert r["available"] is False and r["venues_available"] == ["中山", "阪神"]


def test_year_boundary_picks_nearest_year():
    """12月の測定を、1月の対象日から見ても前年として読む（年は表記に無い）。"""
    got = parse_cushion(CUSHION, date(2027, 1, 5))
    assert date(2026, 12, 13) in got["中山"]


class _FakeFetcher:
    def __init__(self):
        self.calls = []

    def get(self, url, *, source, page_kind, source_key, bypass_cache=False):
        from umagic.sources.base import RawPage
        self.calls.append((url.rsplit("/", 1)[-1], page_kind, bypass_cache))
        body = (CUSHION if "cushion" in url else MOIST).encode("cp932")
        return RawPage(source=source, page_kind=page_kind, source_key=source_key, url=url, body=body,
                       encoding="unknown", fetched_at=datetime.now(timezone.utc), from_cache=False)


def test_fetch_never_uses_cache_and_decodes_shift_jis():
    f = _FakeFetcher()
    r = fetch_track_measure(f, "中山", target_date=REF)
    assert r["target_day"]["cushion"]["label"] == "標準"
    assert f.calls == [("_data_cushion.html", "jra_baba_cushion", True), ("_data_moist.html", "jra_baba_moist", True)]
