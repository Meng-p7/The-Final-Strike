import json
from argparse import Namespace
from pathlib import Path

from verifier.api import _public, _sample_hidden, cmd_init, cmd_observe


def test_hidden_sampling_is_deterministic_and_in_range():
    first = _sample_hidden(42)
    second = _sample_hidden(42)
    assert first == second
    assert 0.08 <= first["friction_mu"] <= 0.22
    assert 0.35 <= first["stone_mass"] <= 0.85
    assert 0.7 <= abs(first["tilt_deg"]) <= 2.1


def test_public_filter_removes_hidden_fields():
    payload = {"seed": 42, "friction_mu": 0.1, "nested": [{"stone_mass": 0.6, "ok": True}]}
    assert _public(payload) == {"nested": [{"ok": True}]}


def test_init_and_observe_do_not_leak_hidden_parameters(tmp_path: Path):
    session_dir = tmp_path / "session"
    args = Namespace(
        session_dir=str(session_dir),
        seed=42,
        clock="paused",
        renderer="none",
        device="cpu",
    )
    init = cmd_init(args)
    assert init["ok"] is True
    assert init["practice_left"] == 3
    state = json.loads((session_dir / "state.json").read_text(encoding="utf-8"))
    assert state["seed"] == 42
    observed = cmd_observe(Namespace(session_dir=str(session_dir)))
    assert "seed" not in observed
    assert "friction_mu" not in observed
    assert "stone_mass" not in observed
    assert "tilt_deg" not in observed
    assert observed["target_xy"] == [1.65, 0.0]
