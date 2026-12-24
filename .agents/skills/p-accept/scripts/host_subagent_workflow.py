"""Background Antigravity `run_workflow` driver for P-Accept `host-subagent` mode.

Executes all pending P-Accept evaluation waves (`stage_a*` -> `stage_b` -> `stage_c_prosecutor`
-> `stage_c_defender` -> `stage_c` -> Stage 2 -> `finalize`) inside a single workflow run using a
bounded `asyncio.Semaphore(3..4)` and disk-staged Stage A verification to prevent truncation.

Launch via `run_workflow(ScriptPath=".agents/skills/p-accept/scripts/host_subagent_workflow.py", Args=...)`
with `Args={"evaluate_args": ["evaluate", "--candidate", ..., "--out", ...], "concurrency": 3}`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Callable


DISK_ACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string"},
        "output_path": {"type": "string"},
    },
    "required": ["status", "output_path"],
}

INLINE_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
}

_PENDING_TASKS_RE = re.compile(
    r"Exported\s+\d+\s+isolated\s+blind\s+task\(s\)\s+to:\s*\n\s*(.+?tasks\.json)",
    re.MULTILINE,
)


def _clamp_concurrency(raw: Any) -> int:
    try:
        val = int(raw) if raw is not None else 3
    except (TypeError, ValueError):
        val = 3
    return max(1, min(4, val))


def _normalize_eval_args(raw_args: dict[str, Any]) -> list[str]:
    ev_args = raw_args.get("evaluate_args")
    if isinstance(ev_args, str):
        tokens = shlex.split(ev_args)
    elif isinstance(ev_args, list):
        tokens = [str(x) for x in ev_args]
    else:
        raise ValueError("workflow Args must provide 'evaluate_args' (list of CLI arguments).")
    if not tokens:
        raise ValueError("'evaluate_args' must not be empty.")
    if tokens[0] in ("p-accept", "p_accept"):
        tokens = tokens[1:]
    if tokens and tokens[0] != "evaluate":
        tokens = ["evaluate", *tokens]
    return tokens


def _extract_arg_value(tokens: list[str], flag: str) -> str | None:
    for idx, tok in enumerate(tokens):
        if tok == flag and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


def _resolve_path(raw: str, base: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p)


def _resolve_repo_root(raw_args: dict[str, Any], workspaces: tuple[str, ...] | list[str]) -> Path:
    explicit = raw_args.get("repo_root")
    if explicit:
        return Path(str(explicit)).expanduser().resolve()
    if workspaces:
        return Path(str(workspaces[0])).expanduser().resolve()
    return Path.cwd().resolve()


def _resolve_runner(repo_root: Path, explicit_python: str | None = None) -> tuple[list[str], Path | None]:
    """Return `(p_accept_cli_prefix, python_exe_for_validation)`."""
    if explicit_python:
        py = _resolve_path(str(explicit_python), repo_root)
        return [str(py), "-m", "p_accept.cli"], py

    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return [str(venv_py), "-m", "p_accept.cli"], venv_py

    p_accept_bin = shutil.which("p-accept")
    if p_accept_bin:
        bin_path = Path(p_accept_bin).resolve()
        for cand in (bin_path.parent / "python3", bin_path.parent / "python"):
            if cand.is_file():
                return [p_accept_bin], cand
        return [p_accept_bin], None

    return [sys.executable, "-m", "p_accept.cli"], Path(sys.executable)


def _extract_balanced_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object strictly from disk text, failing loudly on truncation or malformed braces."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("JSON output appears truncated or missing enclosing '{...}'.")
        parsed = json.loads(text[start : end + 1])

    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Output JSON must be a non-empty JSON object.")
    return parsed


def _is_quota_error(exc: BaseException | str) -> bool:
    msg = str(exc)
    low = msg.lower()
    return "429" in msg or "resource_exhausted" in low or "rate limit" in low or "quota" in low


async def _run_cli(
    cmd: list[str],
    cwd: Path,
    repo_root: Path,
    *,
    progress_file: str | None = None,
) -> tuple[int, str, str]:
    env = dict(os.environ)
    src_dir = repo_root / "src"
    if src_dir.is_dir():
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur_pp}" if cur_pp else str(src_dir)
    if progress_file:
        env["P_ACCEPT_PROGRESS_FILE"] = str(progress_file)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _validate_disk_task_json(
    output_path: Path,
    task: dict[str, Any],
    *,
    python_exe: Path | None,
    repo_root: Path,
) -> dict[str, Any]:
    """Read and strictly validate a persisted task response JSON file to catch truncation."""
    if not output_path.is_file():
        raise ValueError(f"Expected output JSON missing on disk: {output_path}")
    raw_text = output_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Output JSON file is empty: {output_path}")

    parsed = _extract_balanced_json_object(raw_text)

    if python_exe is not None and python_exe.is_file():
        # Run full P-Accept schema validation in the project Python interpreter (keeps workflow driver stdlib-only).
        validator_code = (
            "import json, sys\n"
            "from p_accept.evaluators.base import extract_json_object\n"
            "from p_accept.evaluators.subagent import _validate_subagent_payload\n"
            "try:\n"
            "    payload = json.loads(sys.stdin.read())\n"
            "    parsed = extract_json_object(payload['raw'])\n"
            "    _validate_subagent_payload(payload['task'], parsed)\n"
            "    print(json.dumps(parsed, ensure_ascii=False))\n"
            "except Exception as exc:\n"
            "    sys.stderr.write(f'{type(exc).__name__}: {exc}\\n')\n"
            "    sys.exit(1)\n"
        )
        env = dict(os.environ)
        src_dir = repo_root / "src"
        if src_dir.is_dir():
            cur_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur_pp}" if cur_pp else str(src_dir)
        proc = await asyncio.create_subprocess_exec(
            str(python_exe),
            "-c",
            validator_code,
            cwd=str(repo_root),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_bytes = json.dumps({"task": task, "raw": raw_text}, ensure_ascii=False).encode("utf-8")
        out_b, err_b = await proc.communicate(stdin_bytes)
        if proc.returncode != 0:
            err_msg = (err_b or out_b).decode("utf-8", errors="replace").strip()
            raise ValueError(err_msg or "Schema validation failed.")
        validated = json.loads(out_b.decode("utf-8"))
        # Normalize persisted JSON formatting cleanly back to disk.
        output_path.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return validated

    return parsed


def _build_disk_worker_prompt(
    prompt_path: Path,
    output_path: Path,
    image_paths: list[str],
    *,
    retry_error: str | None = None,
) -> str:
    img_note = (
        f" and ONLY these masked image path(s): {json.dumps(image_paths)}"
        if image_paths
        else ""
    )
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Your previous JSON output failed validation/truncation checks ({retry_error}). "
        f"Ensure the entire valid JSON object is written cleanly to `{output_path}` with all nested braces closed.\n"
        if retry_error
        else ""
    )
    return (
        "Run strictly offline blind paper evaluation for ONE isolated task.\n\n"
        "STRICT ISOLATION & ANTI-TRUNCATION RULES:\n"
        f"1. Read ONLY `{prompt_path}` using `read_file` (continue via StartLine/ByteOffset until EOF if >800 lines or >46KB){img_note}.\n"
        "2. NEVER access, search, list, or read any other files, workspace directories, git history, or web URLs; NEVER run shell commands.\n"
        "3. Follow `=== SYSTEM INSTRUCTIONS ===` and `=== USER PROMPT ===` inside that prompt file strictly.\n"
        f"4. Write ONLY a single complete, pretty-printed multi-line JSON object (zero markdown fences, zero commentary) directly to `{output_path}` using `write_file` (`Overwrite: true`). Writing directly to disk avoids tool-call truncation.\n"
        f"5. Only AFTER writing `{output_path}`, call `finish` with `{{\"status\": \"ok\", \"output_path\": \"{output_path}\"}}`."
        f"{retry_note}"
    )


def _build_inline_worker_prompt(
    task: dict[str, Any],
    *,
    retry_error: str | None = None,
) -> str:
    img_note = (
        f"\nATTACHED MASKED IMAGES (read ONLY these): {json.dumps(task.get('image_paths') or [])}\n"
        if task.get("image_paths")
        else ""
    )
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Previous JSON output was truncated/invalid ({retry_error}). Ensure complete valid JSON closing all nested braces.\n"
        if retry_error
        else ""
    )
    return (
        "STRICT OFFLINE BLIND EVALUATION: Do NOT call web search or read any workspace files other than listed masked image paths.\n"
        f"{img_note}{retry_note}"
        f"=== SYSTEM INSTRUCTIONS ===\n{task['system_prompt']}\n\n"
        f"=== USER PROMPT ===\n{task['user_prompt']}\n"
    )


async def run_host_subagent_pipeline(
    raw_args: dict[str, Any],
    *,
    agent_fn: Callable[..., Any],
    phase_fn: Callable[[str], Any],
    log_fn: Callable[[str], Any],
    workspaces: tuple[str, ...] | list[str] = (),
    cli_runner: Callable[[list[str], Path, Path], Any] | None = None,
    disk_validator: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Drive P-Accept CLI waves (`A -> B -> C1 -> C2 -> C3 -> finalize`) via bounded parallel agents."""
    eval_tokens = _normalize_eval_args(raw_args)
    repo_root = _resolve_repo_root(raw_args, workspaces)
    concurrency = _clamp_concurrency(raw_args.get("concurrency", 3))
    model_tier = str(raw_args.get("model") or "inherit")
    agent_type = str(raw_args.get("agent_type") or "self")
    max_waves = max(1, int(raw_args.get("max_waves", 36)))
    max_retries = max(1, int(raw_args.get("max_retries", 2)))
    timeout_s = max(60, int(raw_args.get("timeout_s", 480)))

    raw_progress = raw_args.get("progress_file")
    progress_file = str(raw_progress).strip() if raw_progress else (os.environ.get("P_ACCEPT_PROGRESS_FILE") or "").strip() or None
    cli_prefix, python_exe = _resolve_runner(repo_root, raw_args.get("python_bin"))
    if cli_runner is not None:
        exec_cli = cli_runner
    else:
        exec_cli = lambda cmd, cwd, rr: _run_cli(cmd, cwd, rr, progress_file=progress_file)
    validate_disk = disk_validator or (
        lambda p, t: _validate_disk_task_json(p, t, python_exe=python_exe, repo_root=repo_root)
    )

    explicit_sub_dir = _extract_arg_value(eval_tokens, "--subagent-dir")
    out_flag = _extract_arg_value(eval_tokens, "--out") or _extract_arg_value(eval_tokens, "-o")
    fallback_sub_dir = (
        _resolve_path(explicit_sub_dir, repo_root)
        if explicit_sub_dir
        else ((_resolve_path(out_flag, repo_root).parent / ".p_accept_subagent") if out_flag else (repo_root / ".p_accept_subagent"))
    )

    use_disk_io = bool(raw_args.get("use_disk_io", agent_type != "offline_blind_reviewer"))
    waves_done: list[dict[str, Any]] = []

    for wave_idx in range(1, max_waves + 1):
        rc, out_txt, err_txt = await exec_cli([*cli_prefix, *eval_tokens], repo_root, repo_root)
        if rc == 0:
            phase_fn("Finalize")
            log_fn(f"Pipeline finalized cleanly after {wave_idx - 1} subagent wave(s).")
            return {
                "status": "completed",
                "waves": waves_done,
                "stdout": out_txt,
            }
        if rc == 2:
            raise RuntimeError(f"Protocol or sanity gate halted pipeline (exit 2):\n{err_txt or out_txt}")
        if rc != 3:
            raise RuntimeError(f"p-accept failed (exit {rc}):\n{err_txt or out_txt}")

        m_tasks = _PENDING_TASKS_RE.search(out_txt)
        tasks_path = (
            _resolve_path(m_tasks.group(1).strip(), repo_root)
            if m_tasks
            else fallback_sub_dir / "tasks.json"
        )
        if not tasks_path.is_file():
            raise RuntimeError(f"Exit code 3 returned but tasks.json not found at {tasks_path}\nStdout:\n{out_txt}")

        bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
        stage = str(bundle.get("stage") or "unknown")
        tasks: list[dict[str, Any]] = list(bundle.get("tasks") or [])
        sub_dir = tasks_path.parent
        prompts_dir = sub_dir / "staged_prompts" / stage
        outputs_dir = sub_dir / "staged_outputs" / stage
        prompts_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        phase_fn(f"Wave {wave_idx}: {stage} ({len(tasks)} tasks, semaphore={concurrency})")
        log_fn(f"Wave {wave_idx} [{stage}]: {len(tasks)} task(s), concurrency={concurrency}")

        sem = asyncio.Semaphore(concurrency)
        stop_state: dict[str, Any] = {"halted": False, "reason": ""}

        async def _execute_one(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            tid = str(task.get("task_id") or "task")
            ck = str(task["cache_key"])
            prompt_file = prompts_dir / f"{tid}_{ck[:12]}.txt"
            output_file = outputs_dir / f"{ck}.json"
            image_paths = [str(p) for p in (task.get("image_paths") or [])]

            # Resume fast path if valid validated disk artifact already exists.
            if output_file.is_file():
                try:
                    cached_parsed = await validate_disk(output_file, task)
                    return ck, cached_parsed
                except Exception:
                    output_file.unlink(missing_ok=True)

            if use_disk_io:
                prompt_file.write_text(
                    f"=== SYSTEM INSTRUCTIONS ===\n{task['system_prompt']}\n\n=== USER PROMPT ===\n{task['user_prompt']}\n",
                    encoding="utf-8",
                )

            last_err: str | None = None
            async with sem:
                for attempt in range(1, max_retries + 2):
                    if stop_state["halted"]:
                        raise RuntimeError(f"Aborted due to quota/rate limit: {stop_state['reason']}")
                    try:
                        if use_disk_io:
                            worker_prompt = _build_disk_worker_prompt(
                                prompt_file, output_file, image_paths, retry_error=last_err
                            )
                            res = await asyncio.wait_for(
                                agent_fn(
                                    worker_prompt,
                                    schema=DISK_ACK_SCHEMA,
                                    role=f"{stage} {tid}",
                                    type_name=agent_type,
                                    model=model_tier,
                                ),
                                timeout=timeout_s,
                            )
                            # Support callers/agents that still return parsed object directly inside ack fallback.
                            if isinstance(res, dict) and not output_file.is_file():
                                alt_path = _resolve_path(str(res["output_path"]), repo_root) if res.get("output_path") else None
                                if alt_path and alt_path.is_file():
                                    shutil.copyfile(alt_path, output_file)
                                elif "status" not in res and res:
                                    output_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                        else:
                            worker_prompt = _build_inline_worker_prompt(task, retry_error=last_err)
                            res = await asyncio.wait_for(
                                agent_fn(
                                    worker_prompt,
                                    schema=INLINE_OBJECT_SCHEMA,
                                    role=f"{stage} {tid}",
                                    type_name=agent_type,
                                    model=model_tier,
                                ),
                                timeout=timeout_s,
                            )
                            output_file.write_text(
                                json.dumps(res, indent=2, ensure_ascii=False)
                                if isinstance(res, dict)
                                else str(res or ""),
                                encoding="utf-8",
                            )

                        validated = await validate_disk(output_file, task)
                        return ck, validated
                    except Exception as exc:
                        output_file.unlink(missing_ok=True)
                        if _is_quota_error(exc):
                            stop_state["halted"] = True
                            stop_state["reason"] = str(exc)[:240]
                            raise RuntimeError(f"Quota/rate limit hit on {stage}/{tid}: {stop_state['reason']}") from exc
                        last_err = str(exc)[:300]
                        if attempt > max_retries:
                            raise RuntimeError(
                                f"Task {stage}/{tid} ({ck}) failed disk validation after {attempt} attempt(s): {last_err}"
                            ) from exc
                        log_fn(f"  [retry {attempt}/{max_retries}] {stage}/{tid} validation failed: {last_err}")

            raise RuntimeError(f"Unreachable retry exit on {stage}/{tid}")

        results = await asyncio.gather(*[_execute_one(t) for t in tasks])
        resp_map = {ck: parsed for ck, parsed in results}
        resp_path = sub_dir / f"responses_{stage}_w{wave_idx}.json"
        resp_path.write_text(json.dumps(resp_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        sub_rc, sub_out, sub_err = await exec_cli(
            [*cli_prefix, "submit-subagent-results", "--tasks", str(tasks_path), "--responses", str(resp_path)],
            repo_root,
            repo_root,
        )
        if sub_rc != 0:
            raise RuntimeError(
                f"submit-subagent-results failed for wave {wave_idx} ({stage}):\n{sub_err or sub_out}"
            )
        waves_done.append({"wave": wave_idx, "stage": stage, "tasks": len(tasks), "responses_path": str(resp_path)})
        log_fn(f"Wave {wave_idx} [{stage}] committed ({len(tasks)} tasks).")

    raise RuntimeError(f"Exceeded max_waves={max_waves} without pipeline completion.")


async def _agi_workflow_main() -> dict[str, Any]:
    raw_args = args if isinstance(globals().get("args"), dict) else {}
    ws = globals().get("WORKSPACES", ())
    return await run_host_subagent_pipeline(
        raw_args,
        agent_fn=agent,
        phase_fn=phase,
        log_fn=log,
        workspaces=ws,
    )


await _agi_workflow_main()
