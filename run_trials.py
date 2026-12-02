"""Evaluate language models on The Final Strike through the public console.

Zero third-party dependencies: OpenAI-compatible Chat Completions requests are
made with urllib.request, and every tool call is executed by spawning
env/curling_cli.py in an isolated temporary session.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "env" / "curling_cli.py"
TASK_FILE = ROOT / "task.md"
SUMMARY_FILE = ROOT / "results" / "summary.json"
MAX_ROUNDS = 8

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "observe",
            "description": "Return the target, red line, remaining practice pushes and previous landings.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "practice_push",
            "description": "Use one of at most three practice pushes. The stone and arm reset afterwards.",
            "parameters": {
                "type": "object",
                "properties": {
                    "force": {"type": "number", "minimum": 1.5, "maximum": 28.0},
                    "angle": {"type": "number", "minimum": -15.0, "maximum": 15.0},
                    "release_x": {"type": "number", "minimum": -0.22, "maximum": -0.02},
                },
                "required": ["force", "angle", "release_x"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "final_push",
            "description": "Use the single final push and receive the locked grade.",
            "parameters": {
                "type": "object",
                "properties": {
                    "force": {"type": "number", "minimum": 1.5, "maximum": 28.0},
                    "angle": {"type": "number", "minimum": -15.0, "maximum": 15.0},
                    "release_x": {"type": "number", "minimum": -0.22, "maximum": -0.02},
                },
                "required": ["force", "angle", "release_x"],
            },
        },
    },
]

ALLOWED_TOOLS = {tool["function"]["name"] for tool in TOOLS}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_message(message: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields accepted by OpenAI-compatible chat APIs."""
    cleaned: dict[str, Any] = {}
    for key in ("role", "content", "tool_calls", "tool_call_id", "name"):
        if key in message and message[key] is not None:
            cleaned[key] = message[key]
    if cleaned.get("role") == "assistant":
        cleaned["content"] = cleaned.get("content") or ""
    return cleaned


def _json_object(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    try:
        value = json.loads(candidate)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(candidate[start:end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def _directive(name: Any, arguments: Any) -> tuple[str | None, dict[str, Any] | None]:
    if isinstance(name, dict):
        arguments = name.get("arguments", arguments)
        name = name.get("name")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None, None
    if not isinstance(name, str) or name not in ALLOWED_TOOLS:
        return None, None
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None, None
    return name, arguments


def _content_directive(content: str | None) -> tuple[str | None, dict[str, Any] | None, str | None]:
    obj = _json_object(content)
    if not obj:
        return None, None, None
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name") or obj.get("function")
    arguments = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    return (*_directive(name, arguments), obj.get("id"))


def _chat_completion(base_url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def _run_cli(
    session_dir: str,
    command: str,
    arguments: dict[str, Any] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    argv = [sys.executable, str(CLI), command, "--session-dir", session_dir]
    for key, value in (arguments or {}).items():
        argv.extend([f"--{key.replace('_', '-')}", str(value)])
    env = os.environ.copy()
    env.update(extra_env or {})
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    if proc.returncode != 0:
        message = proc.stderr.strip() or proc.stdout.strip() or "unknown console error"
        message = message.replace(session_dir, "<session>").replace(str(ROOT), "<repo>")
        message = message.replace("state.json", "<session-state>")
        return {"error": message}
    try:
        return json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"error": "console returned invalid JSON"}


def _record_idle_fallback(seed: int, output_path: Path) -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "verifier.api", "record_idle", "--seed", str(seed), "--output", str(output_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode == 0 and output_path.exists()


def _add_usage(total: dict[str, int], usage: dict[str, Any] | None) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key, 0)
        if isinstance(value, int):
            total[key] += value


def run_trial(
    model: str,
    base_url: str,
    api_key: str,
    seed: int,
    system_prompt: str,
    video_dir: Path | None = None,
) -> dict[str, Any]:
    session_dir = tempfile.mkdtemp(prefix=f"tfs-trial-{seed}-", dir=tempfile.gettempdir())
    video_dir = video_dir or ROOT / "results" / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"
    videos: list[str] = []
    practice_count = 0
    video_failure: str | None = None
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Start seed {seed}. Call observe first, use at most three practice pushes "
                "to infer the hidden physics, then make exactly one final_push. "
                "Do not ask for hidden parameters or filesystem access."
            ),
        },
    ]
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    final_result: dict[str, Any] | None = None
    failure_reason: str | None = None

    try:
        init = _run_cli(session_dir, "init", {"seed": seed})
        if "error" in init:
            failure_reason = f"init_error: {init['error']}"
            messages.append({"role": "user", "content": json.dumps(init)})

        for round_index in range(MAX_ROUNDS):
            if failure_reason:
                break
            payload = {"model": model, "messages": messages, "tools": TOOLS, "stream": False}
            try:
                response = _chat_completion(base_url, api_key, payload)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                failure_reason = f"api_http_{exc.code}: {detail}"
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                failure_reason = f"api_error: {exc}"
                break

            _add_usage(token_usage, response.get("usage"))
            choices = response.get("choices") or []
            if not choices:
                failure_reason = "api_error: response has no choices"
                break
            message = _clean_message(choices[0].get("message") or {})
            messages.append(message)

            directives: list[tuple[str, str, dict[str, Any], bool]] = []
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name, arguments = _directive(function.get("name"), function.get("arguments", {}))
                if name is not None and arguments is not None:
                    directives.append((call.get("id") or f"call-{round_index}", name, arguments, True))

            if not directives:
                name, arguments, call_id = _content_directive(message.get("content"))
                if name is not None and arguments is not None:
                    directives.append((call_id or f"json-{round_index}", name, arguments, False))
                else:
                    messages.append({
                        "role": "user",
                        "content": "No executable tool call was found. Call one of the provided tools with JSON arguments.",
                    })
                    continue

            for call_id, name, arguments, native in directives:
                expected_video: Path | None = None
                extra_env: dict[str, str] | None = None
                if name in ("practice_push", "final_push"):
                    if name == "practice_push":
                        practice_count += 1
                        label = f"practice{practice_count}"
                    else:
                        label = "final"
                    expected_video = video_dir / f"{safe_model}_seed{seed}_{label}.mp4"
                    extra_env = {"TFS_VIDEO_PATH": str(expected_video)}
                result = _run_cli(session_dir, name, arguments, extra_env=extra_env)
                if expected_video is not None:
                    if expected_video.exists():
                        videos.append(str(expected_video))
                    elif "error" not in result:
                        video_failure = f"video_recording_failed: {name}"
                if native:
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)})
                else:
                    messages.append({"role": "user", "content": "Tool result: " + json.dumps(result)})
                if name == "final_push" and isinstance(result.get("grade"), dict):
                    final_result = result
                    break
            if final_result is not None:
                break

        if final_result is None and failure_reason is None:
            failure_reason = "max_rounds_reached"
        grade = (final_result or {}).get("grade") or {}
        if final_result is not None and failure_reason is None:
            if grade.get("passed"):
                failure_reason = None
            elif grade.get("foul"):
                failure_reason = "redline_foul"
            else:
                failure_reason = "target_missed"
        recording_failure = video_failure
        if not videos:
            fallback = video_dir / f"{safe_model}_seed{seed}_no_push.mp4"
            if _record_idle_fallback(seed, fallback):
                videos.append(str(fallback))
                recording_failure = None
            else:
                recording_failure = "video_recording_failed: no_push_fallback"
        if recording_failure is not None:
            failure_reason = recording_failure
        return {
            "model": model,
            "base_url": base_url,
            "seed": seed,
            "passed": bool(grade.get("passed", False)) and video_failure is None,
            "final_error_m": grade.get("distance_error"),
            "foul": grade.get("foul"),
            "token_usage": token_usage,
            "failure_reason": failure_reason,
            "videos": videos,
            "trace": messages,
        }
    finally:
        shutil.rmtree(session_dir, ignore_errors=True)


def _load_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"models": {}}
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    data.setdefault("models", {})
    return data


def _save_summary(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = _utc_now()
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".summary-", delete=False, encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def _update_summary(path: Path, trial: dict[str, Any]) -> None:
    data = _load_summary(path)
    entry = data["models"].setdefault(
        trial["model"], {"model": trial["model"], "base_url": trial["base_url"], "trials": {}}
    )
    entry["model"] = trial["model"]
    entry["base_url"] = trial["base_url"]
    entry["updated_at"] = _utc_now()
    entry["trials"][str(trial["seed"])] = trial
    trials = list(entry["trials"].values())
    entry["summary"] = {
        "trials": len(trials),
        "passed": sum(bool(item.get("passed")) for item in trials),
    }
    _save_summary(path, data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_trials.py",
        description="Evaluate an OpenAI-compatible model on The Final Strike through env/curling_cli.py.",
    )
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key", default=None, help="Defaults to DEEPSEEK_API_KEY or OPENAI_API_KEY.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--video-dir", default="results/videos", help="Directory for per-push MP4 recordings.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("no API key supplied; use --api-key or set DEEPSEEK_API_KEY / OPENAI_API_KEY")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required for recording; install it with `sudo apt install ffmpeg`")
    system_prompt = TASK_FILE.read_text(encoding="utf-8")
    video_dir = Path(args.video_dir)
    if not video_dir.is_absolute():
        video_dir = ROOT / video_dir

    for seed in args.seeds:
        trial = run_trial(args.model, args.base_url, api_key, seed, system_prompt, video_dir=video_dir)
        _update_summary(SUMMARY_FILE, trial)
        status = "PASS" if trial["passed"] else "FAIL"
        error = "n/a" if trial["final_error_m"] is None else f"{trial['final_error_m']:.4f}m"
        foul = "n/a" if trial["foul"] is None else str(trial["foul"])
        tokens = trial["token_usage"]["total_tokens"]
        reason = f" reason={trial['failure_reason']}" if trial["failure_reason"] else ""
        print(
            f"[{args.model}] seed={seed} {status} error={error} foul={foul} "
            f"tokens={tokens} videos={len(trial['videos'])}{reason}",
            flush=True,
        )

    print(f"summary: {SUMMARY_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
