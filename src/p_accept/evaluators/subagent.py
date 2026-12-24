"""Host-subagent offline task bridge for GUI agents without local CLI or API credentials.

Exports zero-leakage blinded prompts and masked page montages for one pipeline wave
(Stage A dossiers, Stage B rankings, or Stage C pairwise duels), pauses with exit code 3,
and ingests validated JSON responses into CheckpointStore so the host agent can run
each task in a fresh, isolated subagent without exposing file paths or peer identities.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import (
    BaseOfflineEvaluator,
    CheckpointStore,
    EvalResponse,
    extract_json_object,
)

EXIT_SUBAGENT_PENDING = 3

STAGE_DESCRIPTIONS: dict[str, str] = {
    "stage_a": "Stage A blind forensic technical dossier extraction",
    "stage_a_rubric": "Stage A blind unified Novelty + 5-Dimension calibrated rubric extraction",
    "stage_a_ruler": "Stage A blind scoreless forensic audit & pre-comparison routing lock",
    "stage_a_v41": "Stage A blind factual skeleton & perturbation probe extraction (v4_1)",
    "stage_b": "Stage B blind multi-permutation aspect & overall ranking",
    "stage_c": "Stage C blind bidirectional A/B + B/A pairwise duels",
    "stage_c_prosecutor": "Stage C1 blind isolated auto-slop / triviality prosecutor",
    "stage_c_defender": "Stage C2 evidence-bound defender resolution",
    "stage_c_isolated_pd": "Stage C isolated Prosecutor -> Defender verification",
    "figure_review": "Figure review: a fixed checklist for the candidate's own figures (not part of P(Accept))",
}


class SubagentTasksPending(Exception):
    """Raised when host-subagent tasks must be executed before resuming the pipeline."""

    def __init__(self, stage: str, tasks: list[dict[str, Any]], task_file: Path | None = None) -> None:
        self.stage = stage
        self.tasks = tasks
        self.task_file = task_file
        super().__init__(f"Pending {len(tasks)} isolated host-subagent task(s) for {stage}")


class HostSubagentOfflineEvaluator(BaseOfflineEvaluator):
    """Queue-backed evaluator bridged to isolated host-agent subagents via CheckpointStore."""

    provider = "host-subagent"
    supports_vision: bool = True
    supports_kv_cache: bool = False
    is_host_subagent: bool = True

    def __init__(self, model: str = "subagent") -> None:
        self.model = model or "subagent"
        self._lock = threading.Lock()
        self._pending: list[dict[str, Any]] = []
        self._seen_keys: set[str] = set()

    def queue_task(
        self,
        *,
        cache_key: str,
        stage: str,
        result_field: str,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path] | None = None,
        max_tokens: int = 2048,
        record_template: dict[str, Any] | None = None,
    ) -> None:
        """Record a blinded cache-miss task for isolated subagent execution."""
        with self._lock:
            if cache_key in self._seen_keys:
                return
            self._seen_keys.add(cache_key)
            imgs_payload: list[dict[str, Any]] = []
            for p in (image_paths or []):
                img_p = Path(p)
                if img_p.exists():
                    imgs_payload.append(
                        {
                            "path": str(img_p),
                            "suffix": img_p.suffix.lower() or ".jpg",
                            "bytes": img_p.read_bytes(),
                        }
                    )
            self._pending.append(
                {
                    "cache_key": cache_key,
                    "stage": stage,
                    "result_field": result_field,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "image_paths": [item["path"] for item in imgs_payload],
                    "_image_blobs": imgs_payload,
                    "max_tokens": int(max_tokens),
                    "record_template": dict(record_template or {}),
                }
            )

    @property
    def pending_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._pending)

    def consume_pending_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = list(self._pending)
            self._pending.clear()
            self._seen_keys.clear()
            return tasks

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 1,
    ) -> EvalResponse:
        raise RuntimeError(
            "HostSubagentOfflineEvaluator must be invoked through the wave-aware P-Accept pipeline "
            "(missing cached checkpoint entry)."
        )


def export_subagent_tasks(
    tasks: list[dict[str, Any]],
    *,
    subagent_dir: Path,
    stage: str,
    checkpoint_path: Path,
    model_spec: str,
) -> Path:
    """Write a zero-leak task bundle and isolated masked image copies to `subagent_dir/tasks.json`."""
    subagent_dir = Path(subagent_dir)
    subagent_dir.mkdir(parents=True, exist_ok=True)
    assets_stage_dir = subagent_dir / "assets" / stage
    if assets_stage_dir.exists():
        shutil.rmtree(assets_stage_dir)

    # Deterministically permute task order by cache_key hash so exported t01..tNN
    # indices never leak Candidate-first or alternating A/B slot ordering.
    blind_tasks = sorted(
        tasks,
        key=lambda t: hashlib.sha256(
            f"{t.get('stage', stage)}:{t['cache_key']}".encode("utf-8")
        ).hexdigest(),
    )
    exported: list[dict[str, Any]] = []
    for idx, task in enumerate(blind_tasks, start=1):
        staged_imgs: list[str] = []
        raw_blobs = task.get("_image_blobs") or []
        raw_imgs = task.get("image_paths") or []
        if raw_blobs or raw_imgs:
            item_dir = assets_stage_dir / f"item_{idx:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)
            if raw_blobs:
                for img_idx, blob in enumerate(raw_blobs, start=1):
                    dst = item_dir / f"page_m{img_idx}{blob['suffix']}"
                    dst.write_bytes(blob["bytes"])
                    staged_imgs.append(str(dst.resolve()))
            else:
                for img_idx, raw_img in enumerate(raw_imgs, start=1):
                    src = Path(raw_img)
                    if src.exists():
                        dst = item_dir / f"page_m{img_idx}{src.suffix.lower() or '.jpg'}"
                        shutil.copy2(src, dst)
                        staged_imgs.append(str(dst.resolve()))

        exported.append(
            {
                "task_id": f"t{idx:02d}",
                "cache_key": task["cache_key"],
                "stage": task.get("stage", stage),
                "result_field": task["result_field"],
                "system_prompt": task["system_prompt"],
                "user_prompt": task["user_prompt"],
                "image_paths": staged_imgs,
                "max_tokens": int(task.get("max_tokens", 2048)),
                "record_template": dict(task.get("record_template") or {}),
            }
        )

    bundle = {
        "schema_version": 1,
        "stage": stage,
        "stage_description": STAGE_DESCRIPTIONS.get(stage, stage),
        "model_spec": model_spec,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "offline_rules": [
            "Prefer a single background `run_workflow` script (Semaphore(3~4), A -> B -> C1 -> C2 -> C3 -> finalize, disk validation) when `run_workflow` is available; never manually loop `invoke_subagent` in the main chat turn.",
            "Without `run_workflow`, advise `/compact` or a new conversation first if context is heavy, then run bounded batches of <= 3-4 isolated subagents with no shared history.",
            "Do NOT pass candidate filenames, reference titles, refs_dir paths, or sealed manifests to subagents.",
            "Subagents MUST NOT use web search, browsing, or read any workspace files other than the task's listed masked image_paths.",
            "Persist & schema-validate Stage A JSON on disk before advancing waves to prevent truncation of nested objects.",
        ],
        "tasks": exported,
    }
    tasks_path = subagent_dir / "tasks.json"
    tasks_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return tasks_path


def _normalize_response_map(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        if "responses" in raw and isinstance(raw["responses"], (dict, list)):
            return _normalize_response_map(raw["responses"])
        return dict(raw)
    if isinstance(raw, list):
        out: dict[str, Any] = {}
        seen_tids: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            ck = item.get("cache_key")
            tid = item.get("task_id")
            key = ck or tid
            if key is not None:
                k_str = str(key)
                if k_str in out:
                    raise ValueError(f"Duplicate subagent response key {k_str!r}.")
                if tid is not None:
                    t_str = str(tid)
                    if t_str in seen_tids:
                        raise ValueError(f"Duplicate subagent task_id {t_str!r} in response list.")
                    seen_tids.add(t_str)
                val = item.get("response") if "response" in item else item.get("parsed", item)
                out[k_str] = val
        return out
    raise ValueError("Responses JSON must be a dict keyed by cache_key/task_id or a list of {cache_key, response} objects.")


def _validate_subagent_payload(task: dict[str, Any], parsed: dict[str, Any]) -> None:
    """Validate stage-specific JSON response structure before persisting to CheckpointStore."""
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Response must be a non-empty JSON object.")
    stage = str(task.get("stage") or "").lower()
    tpl = task.get("record_template") or {}
    if stage == "stage_a":
        pv = tpl.get("prompt_version")
        if pv:
            from p_accept.dossier import validate_dossier_payload

            validated = validate_dossier_payload(parsed, prompt_version=str(pv))
            parsed.update(validated)
        return
    if stage == "stage_a_rubric":
        from p_accept.rubric import validate_unified_rubric_payload

        validate_unified_rubric_payload(parsed)
        return
    if stage == "stage_a_ruler":
        from p_accept.rubric import validate_ruler_stage_a_payload

        validate_ruler_stage_a_payload(parsed)
        return
    if stage == "figure_review":
        from p_accept.figure_review import parse_answers

        validated = parse_answers(parsed, [int(number) for number in tpl.get("figures", [])])
        parsed.clear()
        parsed.update(validated)
        return
    if stage == "stage_a_v41":
        from p_accept.rubric import validate_v41_stage_a_payload

        validate_v41_stage_a_payload(parsed)
        return
    if stage == "stage_c_prosecutor":
        from p_accept.rubric import validate_v41_prosecutor_payload

        validate_v41_prosecutor_payload(parsed)
        return
    if stage == "stage_c_defender":
        from p_accept.rubric import (
            validate_v41_defender_charge_coverage,
            validate_v41_defender_payload,
        )

        def_parsed = validate_v41_defender_payload(parsed)
        expected_cids = tpl.get("expected_charge_ids")
        if isinstance(expected_cids, list):
            validate_v41_defender_charge_coverage(def_parsed, expected_cids)
        return
    if stage == "stage_b":
        expected_ids = tpl.get("expected_ids")
        dim = tpl.get("dim")
        active_dims = tpl.get("active_dims")
        require_scoreless = bool(tpl.get("scoreless"))
        if isinstance(expected_ids, list) and expected_ids:
            from p_accept.ranking import _validate_stage_b_fork_payload, _validate_stage_b_joint_payload

            if dim:
                _validate_stage_b_fork_payload(
                    parsed, str(dim), [str(x) for x in expected_ids], require_scoreless=require_scoreless
                )
            elif isinstance(active_dims, list) and active_dims:
                _validate_stage_b_joint_payload(
                    parsed,
                    tuple(str(d) for d in active_dims),
                    [str(x) for x in expected_ids],
                    require_scoreless=require_scoreless,
                )
        else:
            raw_r = parsed.get("ranking") or parsed.get("rankings")
            if not raw_r:
                raise ValueError("Stage B response missing 'ranking' / 'rankings'.")
    elif stage == "stage_c":
        winner = str(parsed.get("winner") or "").strip().upper()
        if tpl.get("binary_only"):
            if "margin_A_minus_B" in parsed:
                raise ValueError("Scoreless Stage C binary duel must not include 'margin_A_minus_B'.")
            if winner not in ("A", "B"):
                raise ValueError("Stage C binary duel 'winner' must be 'A' or 'B'.")
            expected_fields = (
                ("value_comparison", "credibility_comparison", "routing_override_note", "verdict_reason")
                if tpl.get("prompt_version") == "v4_1"
                else ("advocate_A", "advocate_B", "skeptic_A", "skeptic_B", "verdict_reason")
            )
            for fkey in expected_fields:
                fval = parsed.get(fkey)
                if not isinstance(fval, str) or not fval.strip():
                    raise ValueError(f"Stage C binary duel missing or empty string field {fkey!r}.")
            return
        margin = parsed.get("margin_A_minus_B")
        if (
            winner not in ("A", "B")
            or isinstance(margin, bool)
            or margin not in (-3, -2, -1, 1, 2, 3)
            or (margin > 0) != (winner == "A")
        ):
            raise ValueError("Stage C response has invalid 'winner' or inconsistent 'margin_A_minus_B'.")


def submit_subagent_results(
    tasks_path: str | Path,
    responses_path: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> int:
    """Validate subagent JSON responses against `tasks.json` and save them to `CheckpointStore`."""
    bundle = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    tasks = bundle.get("tasks") or []
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"No tasks found in {tasks_path}")

    resolved_ckpt = Path(checkpoint_path) if checkpoint_path else Path(bundle["checkpoint_path"])
    ckpt = CheckpointStore(resolved_ckpt)

    resp_raw = json.loads(Path(responses_path).read_text(encoding="utf-8"))
    resp_map = _normalize_response_map(resp_raw)

    staged_records: list[tuple[str, dict[str, Any]]] = []
    missing: list[str] = []
    seen_task_keys: set[str] = set()
    for task in tasks:
        ck = str(task["cache_key"])
        tid = str(task.get("task_id") or ck)
        if ck in resp_map and tid in resp_map and tid != ck and resp_map[ck] != resp_map[tid]:
            raise ValueError(f"Conflicting subagent responses provided for both cache_key {ck!r} and task_id {tid!r}.")
        if ck in resp_map:
            raw_val = resp_map[ck]
            matched_key = f"ck:{ck}"
        elif tid in resp_map:
            raw_val = resp_map[tid]
            matched_key = f"tid:{tid}"
        else:
            missing.append(f"{tid} ({ck})")
            continue
        if matched_key in seen_task_keys:
            raise ValueError(f"Duplicate subagent key {matched_key!r} matched multiple tasks.")
        seen_task_keys.add(matched_key)

        if isinstance(raw_val, dict):
            parsed = raw_val
        elif isinstance(raw_val, str):
            parsed = extract_json_object(raw_val)
        else:
            raise ValueError(f"Response for {tid} must be a JSON object or JSON string.")

        try:
            _validate_subagent_payload(task, parsed)
        except ValueError as exc:
            raise ValueError(f"Invalid response for {tid} ({ck}): {exc}") from exc

        result_field = str(task.get("result_field") or "parsed")
        record = dict(task.get("record_template") or {})
        record[result_field] = parsed
        staged_records.append((ck, record))

    if missing:
        raise ValueError(f"Missing subagent responses for {len(missing)} task(s): {', '.join(missing[:5])}")
    for ck, record in staged_records:
        ckpt.put(ck, record)
    return len(staged_records)
