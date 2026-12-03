from verifier.config import CONFIG
from verifier.grade import grade


def test_grade_passes_inside_target_without_foul():
    result = grade(1.65, 0.0, False, CONFIG)
    assert result["passed"] is True
    assert result["distance_error"] == 0.0


def test_grade_rejects_miss_and_foul():
    assert grade(1.80, 0.0, False, CONFIG)["passed"] is False
    assert grade(1.65, 0.0, True, CONFIG)["passed"] is False
    assert grade(1.65, 0.0, True, CONFIG)["foul"] is True
