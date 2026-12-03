from verifier.config import CONFIG, SCENE_USD, Versions


def test_locked_versions_match_isaaclab_ga_manifest():
    versions = Versions()
    assert versions.isaaclab == "3.0.0"
    assert versions.newton == "1.6.1"
    assert versions.warp == "1.17.0"
    assert versions.mujoco_warp == "3.12.0"


def test_task_rules_are_unchanged():
    assert CONFIG.rules.max_practice == 3
    assert CONFIG.rules.max_final == 1
    assert CONFIG.geometry.target_xy == (1.65, 0.0)
    assert CONFIG.geometry.target_radius == 0.08
    assert CONFIG.geometry.redline_x == 0.0


def test_canonical_usd_asset_exists():
    assert SCENE_USD.is_file()
