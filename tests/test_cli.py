from click.testing import CliRunner

from sonification import cli as cli_mod
from sonification.cli import cli

STANDARD = ["sonified", "sonified-transpose", "waveform", "waveform-transpose"]


def test_status_reports_complete_and_partial(tmp_path):
    for t in STANDARD:
        (tmp_path / f"GW150914-H1-{t}.wav").write_bytes(b"")
    (tmp_path / "GW170817-L1-sonified.wav").write_bytes(b"")

    result = CliRunner().invoke(cli, ["status", str(tmp_path), "--show-complete"])
    assert result.exit_code == 0
    assert "Complete (1 events)" in result.output
    assert "GW150914" in result.output
    assert "GW170817  missing: sonified-transpose, waveform, waveform-transpose" in result.output


def test_status_missing_directory(tmp_path):
    result = CliRunner().invoke(cli, ["status", str(tmp_path / "nope")])
    assert result.exit_code == 1


def test_batch_continues_after_failure(tmp_path, monkeypatch):
    cat = tmp_path / "cat.json"
    cat.write_text('{"GW1": {"gps": 1, "detectors": ["H1"]}, "GW2": {"gps": 2, "detectors": ["H1"]}}')
    seen = []

    def fake(name, **kwargs):
        seen.append(name)
        if name == "GW1":
            raise RuntimeError("boom")

    monkeypatch.setattr(cli_mod, "_sonify_one", fake)
    result = CliRunner().invoke(
        cli, ["batch", "--catalog", str(cat), "-o", str(tmp_path / "out"), "--no-waveform"]
    )
    assert result.exit_code == 0
    assert seen == ["GW1", "GW2"]
    assert "1 succeeded, 1 failed" in result.output


def test_batch_no_all_variants_flag(tmp_path, monkeypatch):
    cat = tmp_path / "cat.json"
    cat.write_text('{"GW1": {"gps": 1, "detectors": ["H1"]}}')
    captured = {}
    monkeypatch.setattr(cli_mod, "_sonify_one", lambda name, **kw: captured.update(kw))
    result = CliRunner().invoke(
        cli, ["batch", "--catalog", str(cat), "-o", str(tmp_path), "--no-all-variants"]
    )
    assert result.exit_code == 0
    assert captured["effects"] == []
