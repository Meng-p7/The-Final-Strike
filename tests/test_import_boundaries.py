import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_main_runtime_does_not_import_standalone_mujoco():
    for directory in (ROOT / "verifier", ROOT / "env"):
        for path in directory.glob("*.py"):
            assert "mujoco" not in _imports(path), path


def test_legacy_mujoco_code_is_isolated_under_sim_audit():
    assert (ROOT / "sim-audit" / "mujoco" / "scene_builder.py").is_file()
    assert not (ROOT / "verifier" / "scene_builder.py").exists()
    assert not (ROOT / "verifier" / "sim_runner.py").exists()
