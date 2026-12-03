import pytest

from verifier.probes import run_determinism, run_free_slide, validate_scene


@pytest.mark.integration
def test_scene_probe():
    report = validate_scene("cpu")
    assert report["body_count"] >= 16
    assert report["shape_count"] >= 80


@pytest.mark.integration
def test_free_slide_matches_coulomb_friction():
    report = run_free_slide("cpu")
    assert report["finite"] is True
    assert report["relative_error"] < 0.10


@pytest.mark.integration
def test_cpu_probe_is_deterministic():
    assert run_determinism("cpu")["passed"] is True
