"""`D-219` 記録の写し。壊れた記録で良い写しを失わないことを確認する。"""

import pytest

from umagic.backup import backup_records, try_backup_records


@pytest.fixture
def dirs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "predictions_log.jsonl").write_text("a\nb\n")
    (data / "umagic.duckdb").write_text("対象外")
    return data, tmp_path / "backup"


def test_copies_records_only_and_skips_unchanged(dirs):
    data, dest = dirs
    assert backup_records(data, dest)["copied"] == ["predictions_log.jsonl"]
    assert [p.name for p in dest.iterdir()] == ["predictions_log.jsonl"]
    assert backup_records(data, dest)["copied"] == []


def test_append_replaces_without_leaving_old_copy(dirs):
    data, dest = dirs
    backup_records(data, dest)
    (data / "predictions_log.jsonl").write_text("a\nb\nc\n")
    assert backup_records(data, dest)["kept_old"] == []
    assert (dest / "predictions_log.jsonl").read_text() == "a\nb\nc\n"


def test_lost_lines_keep_the_old_copy(dirs):
    data, dest = dirs
    backup_records(data, dest)
    (data / "predictions_log.jsonl").write_text("a\n")
    assert backup_records(data, dest)["kept_old"] == ["predictions_log.jsonl"]
    assert sorted(p.read_text() for p in dest.iterdir()) == ["a\n", "a\nb\n"]


def test_try_backup_reports_failure_without_raising(dirs, tmp_path):
    data, _ = dirs
    assert "error" in try_backup_records(data, tmp_path / "nowhere" / "backup")
