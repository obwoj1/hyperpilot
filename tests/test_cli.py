"""Smoke tests for the CLI surface that CI and the README both rely on."""

from __future__ import annotations

import pytest

from hyperpilot.cli import build_parser, main


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_datasets_command_lists_the_catalogue(capsys):
    assert main(["datasets"]) == 0
    out = capsys.readouterr().out
    assert "breast_cancer" in out
    assert "adult" in out


def test_champions_command_is_empty_before_any_run(capsys):
    assert main(["champions"]) == 0
    assert "no champions" in capsys.readouterr().out


def test_run_command_executes_a_small_study(capsys):
    code = main(
        [
            "run",
            "--dataset",
            "breast_cancer",
            "--model",
            "logistic_regression",
            "--strategy",
            "random",
            "--trials",
            "3",
            "--folds",
            "2",
            "--local-store",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "best cv" in out
    assert "roc_auc" in out


def test_run_with_promote_registers_a_champion(capsys):
    code = main(
        [
            "run",
            "--model",
            "logistic_regression",
            "--strategy",
            "random",
            "--trials",
            "3",
            "--folds",
            "2",
            "--local-store",
            "--promote",
        ]
    )
    assert code == 0
    assert "registry   promoted" in capsys.readouterr().out
