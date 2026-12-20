"""Codex CLI calls isolate user configuration and disable tools for every model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept.dossier import extract_dossier
from p_accept.evaluators import CheckpointStore, cli_adapters, create_evaluator
from p_accept.evaluators.cli_adapters import CodexCLIOfflineEvaluator


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra", "custom-model"])
def test_codex_adapter_isolates_every_model(monkeypatch, model):
    seen = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd))
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    CodexCLIOfflineEvaluator(model=model).complete_json("s", "u")

    cmd = seen[0]
    assert cmd.count("--ignore-user-config") == 1
    configs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-c"]
    assert configs == ['web_search="disabled"', 'model_reasoning_effort="medium"']
    disabled = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--disable"]
    assert disabled == ["apps", "plugins", "shell_tool", "unified_exec", "multi_agent"]
    assert cmd[-1] == "-"


def test_codex_effort_override_survives_retries_with_images(monkeypatch, tmp_path):
    seen = []
    images = [tmp_path / "page_m1.jpg", tmp_path / "page_m2.jpg"]
    for image in images:
        image.touch()

    def fake_run(cmd, **kw):
        seen.append(cmd)
        if len(seen) == 1:
            raise cli_adapters.subprocess.TimeoutExpired(cmd, kw["timeout"])
        return SimpleNamespace(returncode=0, stdout='{"ok": 1}', stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)
    evaluator = create_evaluator("codex:gpt-6.2-sol", reasoning_effort="high")
    assert evaluator.complete_json("s", "u", image_paths=images).parsed == {"ok": 1}
    assert len(seen) == 2
    for cmd in seen:
        assert "--ignore-user-config" in cmd
        assert 'model_reasoning_effort="high"' in cmd
        assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-i"] == list(map(str, images))


def test_codex_dossier_cache_separates_efforts(monkeypatch, tmp_path):
    cache = CheckpointStore(tmp_path / "cache.jsonl")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        valid_payload = json.dumps(
            {
                "research_area": "ml",
                "novelty_and_delta_audit": "Novel delta.",
                "methodology_and_soundness_audit": "Sound.",
                "full_evaluation_and_visual_audit": "Strong.",
                "writing_and_presentation_audit": "Clear.",
                "fatal_flaw_severity": "minor",
                "fatal_flaw_reason": "Minor gap.",
                "champion_strength": "solid",
                "champion_reason": "Solid gain.",
                "key_strengths": ["Clear win"],
                "key_weaknesses_and_gaps": ["Minor sweep"],
            }
        )
        return SimpleNamespace(returncode=0, stdout=valid_payload, stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    for effort in (None, "low", "medium", "high", "low"):
        evaluator = create_evaluator("codex:gpt-6.2-sol", reasoning_effort=effort)
        extract_dossier("paper", "Same paper", evaluator, checkpoint=cache)
    assert len(calls) == len(cache) == 3


def test_codex_rejects_invalid_effort_before_launch():
    with pytest.raises(ValueError, match="reasoning effort"):
        create_evaluator("codex-cli:gpt-6.2-sol", reasoning_effort="invalid")


def test_codex_default_timeout_is_600s(monkeypatch):
    seen_timeouts = []

    def fake_run(cmd, **kw):
        seen_timeouts.append(kw["timeout"])
        Path(cmd[cmd.index("-o") + 1]).write_text('{"ok": 1}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    evaluator = create_evaluator("codex:gpt-6.3-astra")
    assert evaluator.timeout == 600.0
    evaluator.complete_json("s", "u")
    assert seen_timeouts == [600.0]
