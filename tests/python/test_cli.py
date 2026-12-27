"""The holdout is meant to be used once. Nothing here evaluates anything."""

from __future__ import annotations

import json

import pytest

from orpflow import cli
from orpflow.studies import suite


@pytest.fixture
def calls(tmp_path, monkeypatch):
    seen: list[str] = []

    def fake_evaluate(split):
        seen.append(split)
        return {"split": split}

    monkeypatch.setattr(suite, "evaluate", fake_evaluate)
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "research")
    return seen


def test_holdout_is_not_overwritten_without_again(calls, capsys):
    cli.RESULTS.mkdir()
    out = cli.RESULTS / "holdout.json"
    out.write_text("the one and only result")
    assert cli.main(["study", "--split", "holdout"]) == 1
    assert calls == []
    assert out.read_text() == "the one and only result"
    assert "--again" in capsys.readouterr().out


def test_again_overwrites_and_records_the_fingerprint(calls):
    cli.RESULTS.mkdir()
    out = cli.RESULTS / "holdout.json"
    out.write_text("old")
    assert cli.main(["study", "--split", "holdout", "--again"]) == 0
    assert calls == ["holdout"]
    assert json.loads(out.read_text()) == {"split": "holdout", "frozen": cli._fingerprint()}


def test_first_holdout_run_and_repeated_dev_runs_are_allowed(calls):
    assert cli.main(["study", "--split", "holdout"]) == 0
    assert cli.main(["study"]) == 0
    assert cli.main(["study", "--split", "dev"]) == 0
    assert calls == ["holdout", "dev", "dev"]
    assert "frozen" not in json.loads((cli.RESULTS / "dev.json").read_text())


def test_the_holdout_of_the_factor_study_is_protected_too(calls, monkeypatch, capsys):
    from orpflow.factors import suite as factors

    monkeypatch.setattr(factors, "evaluate", lambda split: {"split": split})
    cli.RESULTS.mkdir()
    out = cli.RESULTS / "factors_holdout.json"
    assert cli.main(["factors", "--split", "holdout"]) == 0
    first = out.read_text()
    monkeypatch.setattr(factors, "evaluate", lambda split: {"split": "changed"})
    assert cli.main(["factors", "--split", "holdout"]) == 1
    assert out.read_text() == first and "--again" in capsys.readouterr().out
    assert cli.main(["factors", "--split", "holdout", "--again"]) == 0
    assert "changed" in out.read_text()


def test_unknown_split_is_rejected(calls):
    with pytest.raises(SystemExit):
        cli.main(["study", "--split", "everything"])
    assert calls == []


def test_a_model_already_evaluated_is_not_replaced_without_again(calls, monkeypatch, capsys):
    frozen: list[bool] = []
    monkeypatch.setattr(suite, "freeze", lambda: frozen.append(True))
    assert cli.main(["freeze"]) == 0
    cli.RESULTS.mkdir()
    (cli.RESULTS / "holdout.json").write_text("{}")
    assert cli.main(["freeze"]) == 1
    assert "--again" in capsys.readouterr().out
    assert cli.main(["freeze", "--again"]) == 0
    assert len(frozen) == 2


def test_missing_data_is_one_line_and_not_a_traceback(monkeypatch, capsys):
    from orpflow.factors import trials

    def not_there():
        raise FileNotFoundError("perp_daily.parquet is missing: run `orpflow panel` first")

    monkeypatch.setattr(trials, "write", not_there)
    assert cli.main(["trials"]) == 1
    assert capsys.readouterr().err == (
        "orpflow: perp_daily.parquet is missing: run `orpflow panel` first\n"
    )
