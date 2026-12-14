"""Deterministic offline verifier for controlled RTX 5090 local LLM benchmark receipts.

Checks JSON schema integrity, strict finite/bool/int types, prompt SHA-256
parity against prompts/TEST-PROMPTS.md, llama-bench sample statistics,
Stage 2 pooled throughput & causal speedup ratio arithmetic, Stage 3
tool-eval-bench pass-rate arithmetic, GPU idle VRAM hygiene, allowlisted
public-safe model identities, zero host-path / non-ASCII leaks, and
path-traversal refusal.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runner import IDLE_VRAM_THRESHOLD_MIB, LOOPBACK_HOST, load_prompts_from_markdown

ALLOWED_STAGE1_MODELS = frozenset({
    "Qwen3.8-27B-Q5_K_P",
    "GPT-OSS-20B-MXFP4",
    "Nemotron-3.5-Bolt-E4B-BF16",
    "Gemma-4-E4B-Q8_K_P",
    "Nanbeige4.3-33B-IQ4_XS",
    "flint-UD-Q3_K_XL",
})

ALLOWED_STAGE2_CONFIGS = frozenset({
    "A_qwen38_27b_8k_mtp_off",
    "B_qwen38_27b_8k_mtp_2",
    "C_qwen38_27b_8k_mtp_4",
    "D_qwen38_27b_32k_mtp_off",
    "E_qwen38_27b_32k_mtp_2",
    "F_nemotron_bolt_8k_dflash_off",
    "G_nemotron_bolt_8k_dflash_on",
})

ALLOWED_STAGE3_MODELS = frozenset({
    "Qwen3.8-27B-Q5_K_P",
    "GPT-OSS-20B-MXFP4",
    "Nemotron-3.5-Bolt-E4B-BF16",
    "Gemma-4-E4B-Q8_K_P",
})

ALLOWED_GGUF_FILES = frozenset({
    "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
    "GPT-OSS-20B-Uncensored-HauhauCS-MXFP4-Aggressive.gguf",
    "NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf",
    "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf",
    "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf",
    "Nanbeige_Nanbeige4.3-33B-IQ4_XS.gguf",
    "flint-UD-Q3_K_XL.gguf",
})

EXPECTED_PROMPT_IDS = ("prompt_1_prose", "prompt_2_structured", "prompt_3_coding")

ALLOWED_SPEC_TYPES = frozenset({"none", "draft-mtp", "draft-dflash"})

EXPECTED_STAGE2_COMPARISONS = frozenset({
    ("A_qwen38_27b_8k_mtp_off", "B_qwen38_27b_8k_mtp_2"),
    ("A_qwen38_27b_8k_mtp_off", "C_qwen38_27b_8k_mtp_4"),
    ("D_qwen38_27b_32k_mtp_off", "E_qwen38_27b_32k_mtp_2"),
    ("A_qwen38_27b_8k_mtp_off", "D_qwen38_27b_32k_mtp_off"),
    ("B_qwen38_27b_8k_mtp_2", "E_qwen38_27b_32k_mtp_2"),
    ("F_nemotron_bolt_8k_dflash_off", "G_nemotron_bolt_8k_dflash_on"),
})

HOST_PATH_PATTERNS = (
    re.compile(r"\bfile://", re.IGNORECASE),
    re.compile(r"(?:^|[^A-Za-z0-9_])[A-Za-z]:[\\/]"),
    re.compile(r"(?:^|[^A-Za-z0-9_.-])/(?:home|Users)/[A-Za-z0-9._-]+"),
    re.compile(r"\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9._-]+"),
)

REQUIRED_RECEIPTS = (
    "environment.json",
    "stage1_llama_bench.json",
    "stage2_causal_speculation.json",
    "stage3_tool_eval_short.json",
)


@dataclass
class VerificationFinding:
    code: str
    artifact: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "artifact": self.artifact, "message": self.message}


@dataclass
class VerificationReport:
    ok: bool = True
    checked_files: list[str] = field(default_factory=list)
    findings: list[VerificationFinding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def add_error(self, code: str, artifact: str, message: str) -> None:
        self.ok = False
        self.findings.append(VerificationFinding(code=code, artifact=artifact, message=message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_files": self.checked_files,
            "error_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.summary,
        }


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_safe_path(path: Path, allowed_root: Path | None = None) -> Path:
    """Reject null bytes, traversal components when confined, and escape outside allowed_root."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise ValueError("Path contains null byte.")
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        candidate = (root_resolved / path).resolve() if not path.is_absolute() else path.resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Path traversal refused: {path} escapes {allowed_root}") from exc
        return candidate
    if ".." in path.parts:
        raise ValueError(f"Path traversal segment '..' refused: {path}")
    return path.resolve()


class DuplicateJsonKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


class Utf8BomError(ValueError):
    """Raised when a JSON file begins with a UTF-8 byte order mark."""


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise DuplicateJsonKeyError(f"Duplicate JSON key rejected: {key!r}")
        out[key] = val
    return out


def load_strict_json(path: Path) -> Any:
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise Utf8BomError(
            f"UTF-8 BOM detected in {path.name}; re-save as plain UTF-8 without BOM."
        )
    text = raw_bytes.decode("utf-8")
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_duplicate_keys,
    )


def _scan_string_hygiene(
    text: str,
    artifact: str,
    report: VerificationReport,
    location: str,
    extra_forbidden: tuple[str, ...] = (),
) -> None:
    for pat in HOST_PATH_PATTERNS:
        if pat.search(text):
            report.add_error("HOST_PATH_LEAK", artifact, f"{location}: host path pattern detected")
            break
    if any(ord(ch) > 127 for ch in text):
        report.add_error("NON_ASCII_CONTENT", artifact, f"{location}: non-ASCII character detected")
    low = text.lower()
    for bad in extra_forbidden:
        if bad and bad.lower() in low:
            report.add_error("FORBIDDEN_TOKEN_LEAK", artifact, f"{location}: forbidden token matched")


def _scan_payload_hygiene(
    obj: Any,
    artifact: str,
    report: VerificationReport,
    location: str = "$",
    extra_forbidden: tuple[str, ...] = (),
) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            report.add_error("NON_FINITE_NUMBER", artifact, f"{location}: non-finite number {obj!r}")
        return
    if isinstance(obj, str):
        _scan_string_hygiene(obj, artifact, report, location, extra_forbidden)
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_payload_hygiene(item, artifact, report, f"{location}[{idx}]", extra_forbidden)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                report.add_error("INVALID_KEY_TYPE", artifact, f"{location}: non-string JSON key")
                continue
            _scan_string_hygiene(k, artifact, report, f"{location}.<key:{k}>", extra_forbidden)
            _scan_payload_hygiene(v, artifact, report, f"{location}.{k}", extra_forbidden)


def _check_sanitized_model_path(value: Any, artifact: str, label: str, report: VerificationReport) -> None:
    if not isinstance(value, str) or not value.startswith("<MODELS_DIR>/"):
        report.add_error("INVALID_MODEL_PATH", artifact, f"{label}: expected '<MODELS_DIR>/<filename>', got {value!r}")
        return
    fname = value[len("<MODELS_DIR>/"):]
    if "/" in fname or "\\" in fname or ".." in fname:
        report.add_error("INVALID_MODEL_PATH", artifact, f"{label}: path separator or traversal inside filename {fname!r}")
        return
    if fname not in ALLOWED_GGUF_FILES:
        report.add_error("UNEXPECTED_MODEL_FILE", artifact, f"{label}: filename {fname!r} is not in public-safe allowlist")


def _verify_vram_hygiene(rec: dict[str, Any], artifact: str, label: str, report: VerificationReport) -> None:
    before = rec.get("vram_idle_before_mib")
    after = rec.get("vram_idle_after_mib")
    peak = rec.get("vram_peak_mib")
    if not is_finite_number(before) or float(before) < 0 or float(before) >= IDLE_VRAM_THRESHOLD_MIB:
        report.add_error("VRAM_IDLE_HYGIENE", artifact, f"{label}: vram_idle_before_mib={before!r} violates <{IDLE_VRAM_THRESHOLD_MIB}")
    if not is_finite_number(after) or float(after) < 0 or float(after) >= IDLE_VRAM_THRESHOLD_MIB:
        report.add_error("VRAM_IDLE_HYGIENE", artifact, f"{label}: vram_idle_after_mib={after!r} violates <{IDLE_VRAM_THRESHOLD_MIB}")
    if peak is not None:
        if not is_finite_number(peak) or float(peak) < 0:
            report.add_error("INVALID_VRAM_PEAK", artifact, f"{label}: invalid vram_peak_mib={peak!r}")
        elif is_finite_number(before) and float(peak) + 50.0 < float(before):
            report.add_error("INVALID_VRAM_PEAK", artifact, f"{label}: vram_peak_mib={peak} below idle_before={before}")


def _verify_environment(doc: Any, report: VerificationReport) -> None:
    art = "environment.json"
    if not isinstance(doc, dict):
        report.add_error("SCHEMA_ROOT", art, "Root must be a JSON object")
        return
    for key in ("schema_version", "captured_at_utc", "hardware", "runtime", "benchmark_policy"):
        if key not in doc:
            report.add_error("MISSING_FIELD", art, f"Missing required key {key!r}")
    hw = doc.get("hardware")
    if isinstance(hw, dict):
        if not is_finite_number(hw.get("vram_total_mib")) or float(hw["vram_total_mib"]) <= 0:
            report.add_error("INVALID_FIELD", art, "hardware.vram_total_mib must be a positive finite number")
        if not isinstance(hw.get("gpu_name"), str) or not hw["gpu_name"].strip():
            report.add_error("INVALID_FIELD", art, "hardware.gpu_name must be a non-empty string")
        if not isinstance(hw.get("driver_version"), str) or not hw["driver_version"].strip():
            report.add_error("INVALID_FIELD", art, "hardware.driver_version must be a non-empty string")
    else:
        report.add_error("INVALID_FIELD", art, "hardware must be an object")

    rt = doc.get("runtime")
    if isinstance(rt, dict):
        cuda_str = rt.get("cuda_device_verified")
        if not isinstance(cuda_str, str) or "CUDA0" not in cuda_str:
            report.add_error("CUDA_UNVERIFIED", art, "runtime.cuda_device_verified must confirm CUDA0")
        if not is_strict_int(rt.get("llama_cpp_build")) or int(rt["llama_cpp_build"]) <= 0:
            report.add_error("INVALID_FIELD", art, "runtime.llama_cpp_build must be a positive integer")
        if not isinstance(rt.get("llama_cpp_commit"), str) or not rt["llama_cpp_commit"].strip():
            report.add_error("INVALID_FIELD", art, "runtime.llama_cpp_commit must be a non-empty string")
    else:
        report.add_error("INVALID_FIELD", art, "runtime must be an object")

    pol = doc.get("benchmark_policy")
    if isinstance(pol, dict):
        if pol.get("bind_host") != LOOPBACK_HOST:
            report.add_error("NON_LOOPBACK_BIND", art, f"benchmark_policy.bind_host must be {LOOPBACK_HOST!r}")
        if pol.get("single_resident_model") is not True:
            report.add_error("POLICY_VIOLATION", art, "benchmark_policy.single_resident_model must be true")
    else:
        report.add_error("INVALID_FIELD", art, "benchmark_policy must be an object")


def _verify_stage1(doc: Any, report: VerificationReport) -> dict[str, Any]:
    art = "stage1_llama_bench.json"
    summary: dict[str, Any] = {"models_total": 0, "models_ok": 0}
    if not isinstance(doc, dict):
        report.add_error("SCHEMA_ROOT", art, "Root must be a JSON object")
        return summary
    if doc.get("stage") != "stage1_llama_bench":
        report.add_error("STAGE_MISMATCH", art, f"Unexpected stage={doc.get('stage')!r}")
    params = doc.get("parameters")
    reps = 3
    if isinstance(params, dict):
        if is_strict_int(params.get("repetitions")) and int(params["repetitions"]) > 0:
            reps = int(params["repetitions"])
        else:
            report.add_error("INVALID_FIELD", art, "parameters.repetitions must be a positive integer")
        if not is_strict_int(params.get("n_prompt")) or int(params["n_prompt"]) != 512:
            report.add_error("INVALID_FIELD", art, f"parameters.n_prompt must be strict int 512, got {params.get('n_prompt')!r}")
        if not is_strict_int(params.get("n_gen")) or int(params["n_gen"]) != 128:
            report.add_error("INVALID_FIELD", art, f"parameters.n_gen must be strict int 128, got {params.get('n_gen')!r}")
    else:
        report.add_error("MISSING_FIELD", art, "parameters object missing")

    models = doc.get("models")
    if not isinstance(models, list):
        report.add_error("INVALID_FIELD", art, "models must be a list")
        return summary

    seen: set[str] = set()
    ok_count = 0
    for idx, rec in enumerate(models):
        if not isinstance(rec, dict):
            report.add_error("INVALID_ROW", art, f"models[{idx}] must be an object")
            continue
        mid = rec.get("model_id")
        if not isinstance(mid, str) or mid not in ALLOWED_STAGE1_MODELS:
            report.add_error("UNEXPECTED_MODEL_ID", art, f"models[{idx}]: model_id {mid!r} not in Stage 1 allowlist")
            continue
        if mid in seen:
            report.add_error("DUPLICATE_MODEL_ID", art, f"Duplicate model_id {mid!r}")
        seen.add(mid)
        _check_sanitized_model_path(rec.get("model_path"), art, mid, report)
        _verify_vram_hygiene(rec, art, mid, report)
        if not is_finite_number(rec.get("weight_size_gib")) or float(rec["weight_size_gib"]) <= 0:
            report.add_error("INVALID_FIELD", art, f"{mid}: weight_size_gib must be positive finite")

        status = rec.get("status")
        if status == "ok":
            ok_count += 1
            if not is_strict_int(rec.get("exit_code")) or int(rec["exit_code"]) != 0:
                report.add_error("INVALID_EXIT_CODE", art, f"{mid}: exit_code must be strict int 0 when status='ok', got {rec.get('exit_code')!r}")
            if not is_strict_int(rec.get("n_params")) or int(rec["n_params"]) <= 0:
                report.add_error("INVALID_FIELD", art, f"{mid}: n_params must be a positive strict int, got {rec.get('n_params')!r}")
            for metric_key, exp_np, exp_ng in (("pp512", 512, 0), ("tg128", 0, 128)):
                m = rec.get(metric_key)
                if not isinstance(m, dict):
                    report.add_error("MISSING_METRIC", art, f"{mid}: missing {metric_key}")
                    continue
                if not is_strict_int(m.get("n_prompt")) or int(m["n_prompt"]) != exp_np:
                    report.add_error(
                        "INVALID_METRIC_SHAPE",
                        art,
                        f"{mid}.{metric_key}.n_prompt must be strict int {exp_np}, got {m.get('n_prompt')!r}",
                    )
                if not is_strict_int(m.get("n_gen")) or int(m["n_gen"]) != exp_ng:
                    report.add_error(
                        "INVALID_METRIC_SHAPE",
                        art,
                        f"{mid}.{metric_key}.n_gen must be strict int {exp_ng}, got {m.get('n_gen')!r}",
                    )
                avg_ts = m.get("avg_ts")
                sd_ts = m.get("stddev_ts")
                samples = m.get("samples_ts")
                if not is_finite_number(avg_ts) or float(avg_ts) <= 0:
                    report.add_error("INVALID_METRIC", art, f"{mid}.{metric_key}.avg_ts must be positive finite")
                if not is_finite_number(sd_ts) or float(sd_ts) < 0:
                    report.add_error("INVALID_METRIC", art, f"{mid}.{metric_key}.stddev_ts must be non-negative finite")
                if not isinstance(samples, list) or len(samples) != reps or not all(is_finite_number(x) and float(x) > 0 for x in samples):
                    report.add_error("INVALID_SAMPLES", art, f"{mid}.{metric_key}.samples_ts must have {reps} positive finite numbers")
                elif is_finite_number(avg_ts) and is_finite_number(sd_ts):
                    expected_mean = statistics.fmean(float(x) for x in samples)
                    if abs(expected_mean - float(avg_ts)) > max(0.1, expected_mean * 0.005):
                        report.add_error(
                            "METRIC_MATH_MISMATCH",
                            art,
                            f"{mid}.{metric_key}.avg_ts={avg_ts} disagrees with mean(samples_ts)={expected_mean:.4f}",
                        )
                    if len(samples) >= 2:
                        # llama-bench computes sample stddev (ddof=1)
                        expected_sd = statistics.stdev(float(x) for x in samples)
                        if abs(expected_sd - float(sd_ts)) > max(0.15, expected_mean * 0.01):
                            report.add_error(
                                "METRIC_MATH_MISMATCH",
                                art,
                                f"{mid}.{metric_key}.stddev_ts={sd_ts} disagrees with stdev(samples_ts)={expected_sd:.4f}",
                            )
        elif status == "error":
            if not isinstance(rec.get("error"), str) or not rec["error"].strip():
                report.add_error("MISSING_ERROR_DETAIL", art, f"{mid}: status='error' must record error detail")
        else:
            report.add_error("INVALID_STATUS", art, f"{mid}: invalid status={status!r}")

    missing = sorted(ALLOWED_STAGE1_MODELS - seen)
    if missing:
        report.add_error("MISSING_STAGE1_MODELS", art, f"Missing Stage 1 models: {missing}")
    summary["models_total"] = len(seen)
    summary["models_ok"] = ok_count
    return summary


def _verify_stage2(doc: Any, prompts_expected: dict[str, dict[str, Any]], report: VerificationReport) -> dict[str, Any]:
    art = "stage2_causal_speculation.json"
    summary: dict[str, Any] = {"configs_total": 0, "configs_ok": 0, "comparisons_ok": 0}
    if not isinstance(doc, dict):
        report.add_error("SCHEMA_ROOT", art, "Root must be a JSON object")
        return summary
    if doc.get("stage") != "stage2_causal_speculation":
        report.add_error("STAGE_MISMATCH", art, f"Unexpected stage={doc.get('stage')!r}")

    sampling = doc.get("sampling")
    if isinstance(sampling, dict):
        if not is_finite_number(sampling.get("temperature")) or float(sampling["temperature"]) != 0.0:
            report.add_error("SAMPLING_MISMATCH", art, f"Expected deterministic temperature=0.0, got {sampling.get('temperature')!r}")
        if not is_strict_int(sampling.get("seed")) or int(sampling["seed"]) != 42:
            report.add_error("SAMPLING_MISMATCH", art, f"Expected seed=42, got {sampling.get('seed')!r}")
        if sampling.get("cache_prompt") is not False:
            report.add_error("SAMPLING_MISMATCH", art, "Expected cache_prompt=false")
        if not is_strict_int(sampling.get("max_tokens")) or int(sampling["max_tokens"]) <= 0:
            report.add_error("SAMPLING_MISMATCH", art, "max_tokens must be a positive integer")
    else:
        report.add_error("MISSING_FIELD", art, "Missing sampling object")

    manifest = doc.get("prompts_manifest")
    if not isinstance(manifest, dict):
        report.add_error("MISSING_FIELD", art, "Missing prompts_manifest")
    else:
        for pid in EXPECTED_PROMPT_IDS:
            entry = manifest.get(pid)
            exp_sha = prompts_expected[pid]["sha256"]
            if not isinstance(entry, dict) or entry.get("sha256") != exp_sha:
                report.add_error(
                    "PROMPT_HASH_MISMATCH",
                    art,
                    f"prompts_manifest[{pid}].sha256 does not match prompts/TEST-PROMPTS.md ({exp_sha})",
                )

    configs = doc.get("configs")
    if not isinstance(configs, list):
        report.add_error("INVALID_FIELD", art, "configs must be a list")
        return summary

    by_id: dict[str, dict[str, Any]] = {}
    ok_count = 0
    for idx, cfg in enumerate(configs):
        if not isinstance(cfg, dict):
            report.add_error("INVALID_ROW", art, f"configs[{idx}] must be an object")
            continue
        cid = cfg.get("config_id")
        if not isinstance(cid, str) or cid not in ALLOWED_STAGE2_CONFIGS:
            report.add_error("UNEXPECTED_CONFIG_ID", art, f"configs[{idx}]: unexpected config_id={cid!r}")
            continue
        if cid in by_id:
            report.add_error("DUPLICATE_CONFIG_ID", art, f"Duplicate config_id {cid!r}")
        by_id[cid] = cfg

        mid = cfg.get("model_id")
        if mid not in ALLOWED_STAGE1_MODELS:
            report.add_error("UNEXPECTED_MODEL_ID", art, f"{cid}: model_id {mid!r} not in allowlist")
        _check_sanitized_model_path(cfg.get("model_path"), art, cid, report)
        if cfg.get("drafter_path") is not None:
            _check_sanitized_model_path(cfg.get("drafter_path"), art, f"{cid}.drafter_path", report)
        _verify_vram_hygiene(cfg, art, cid, report)

        ctx_size = cfg.get("ctx_size")
        ctx_valid = is_strict_int(ctx_size) and int(ctx_size) > 0
        if not ctx_valid:
            report.add_error("INVALID_CTX_SIZE", art, f"{cid}: ctx_size must be a positive strict int, got {ctx_size!r}")

        req_spec = cfg.get("requested_spec_type")
        if not isinstance(req_spec, str) or req_spec not in ALLOWED_SPEC_TYPES:
            report.add_error("INVALID_SPEC_TYPE", art, f"{cid}: requested_spec_type={req_spec!r} not in {sorted(ALLOWED_SPEC_TYPES)}")
        is_speculative = isinstance(req_spec, str) and req_spec in ALLOWED_SPEC_TYPES and req_spec != "none"

        req_draft_max = cfg.get("requested_draft_max")
        if not is_strict_int(req_draft_max) or int(req_draft_max) < 0:
            report.add_error("INVALID_FIELD", art, f"{cid}: requested_draft_max must be a non-negative strict int, got {req_draft_max!r}")
        elif is_speculative and int(req_draft_max) <= 0:
            report.add_error("INVALID_FIELD", art, f"{cid}: speculative config requires requested_draft_max > 0")
        elif req_spec == "none" and int(req_draft_max) != 0:
            report.add_error("INVALID_FIELD", art, f"{cid}: non-speculative config requires requested_draft_max == 0")

        status = cfg.get("status")
        if status == "error":
            if not isinstance(cfg.get("error"), str) or not cfg["error"].strip():
                report.add_error("MISSING_ERROR_DETAIL", art, f"{cid}: status='error' must include exact error detail")
            continue
        if status != "ok":
            report.add_error("INVALID_STATUS", art, f"{cid}: invalid status={status!r}")
            continue

        ok_count += 1
        es = cfg.get("effective_settings")
        if not isinstance(es, dict):
            report.add_error("MISSING_EFFECTIVE_SETTINGS", art, f"{cid}: missing effective_settings object")
        else:
            if es.get("fallback_detected") is not False:
                report.add_error("SILENT_FALLBACK_DETECTED", art, f"{cid}: effective_settings.fallback_detected must be false, got {es.get('fallback_detected')!r}")
            fb_lines = es.get("fallback_lines")
            if not isinstance(fb_lines, list) or len(fb_lines) > 0:
                report.add_error("SILENT_FALLBACK_DETECTED", art, f"{cid}: effective_settings.fallback_lines must be empty")
            es_n_ctx = es.get("n_ctx")
            if not is_strict_int(es_n_ctx) or (ctx_valid and int(es_n_ctx) != int(ctx_size)):
                report.add_error("CTX_SIZE_MISMATCH", art, f"{cid}: effective_settings.n_ctx={es_n_ctx!r} does not match ctx_size={ctx_size!r}")
            spec_active = es.get("speculative_active_from_log")
            if not isinstance(spec_active, bool):
                report.add_error("SPECULATION_NOT_ACTIVE", art, f"{cid}: speculative_active_from_log must be bool, got {spec_active!r}")
            elif is_speculative and spec_active is not True:
                report.add_error("SPECULATION_NOT_ACTIVE", art, f"{cid}: speculative config requires effective_settings.speculative_active_from_log=true")
            elif req_spec == "none" and spec_active is not False:
                report.add_error("UNEXPECTED_SPECULATION_ACTIVE", art, f"{cid}: non-speculative config must have speculative_active_from_log=false")

        pruns = cfg.get("prompts")
        if not isinstance(pruns, list) or len(pruns) != len(EXPECTED_PROMPT_IDS):
            report.add_error("MISSING_PROMPTS", art, f"{cid}: expected {len(EXPECTED_PROMPT_IDS)} prompt runs")
            continue

        sum_pn = 0
        sum_gn = 0
        sum_pms = 0.0
        sum_gms = 0.0
        seen_pids: list[str] = []
        draft_ns: list[int] = []
        draft_accs: list[int] = []

        for pr in pruns:
            if not isinstance(pr, dict):
                report.add_error("INVALID_ROW", art, f"{cid}: non-object prompt run")
                continue
            pid = pr.get("prompt_id")
            if pid not in prompts_expected:
                report.add_error("UNEXPECTED_PROMPT_ID", art, f"{cid}: unexpected prompt_id={pid!r}")
                continue
            seen_pids.append(pid)
            if pr.get("prompt_sha256") != prompts_expected[pid]["sha256"]:
                report.add_error("PROMPT_HASH_MISMATCH", art, f"{cid}.{pid}: prompt_sha256 mismatch")
            if pr.get("status") != "ok":
                report.add_error("INCOMPLETE_PROMPT", art, f"{cid}.{pid}: prompt status is not ok in ok config")
                continue
            pn = pr.get("prompt_n")
            gn = pr.get("predicted_n")
            pms = pr.get("prompt_ms")
            gms = pr.get("predicted_ms")
            pp = pr.get("prompt_per_second")
            tg = pr.get("predicted_per_second")
            if not (is_strict_int(pn) and int(pn) > 0 and is_strict_int(gn) and int(gn) > 0):
                report.add_error("INVALID_TOKEN_COUNTS", art, f"{cid}.{pid}: prompt_n/predicted_n must be positive ints")
                continue
            if not (is_finite_number(pms) and float(pms) > 0 and is_finite_number(gms) and float(gms) > 0):
                report.add_error("INVALID_TIMINGS", art, f"{cid}.{pid}: prompt_ms/predicted_ms must be positive finite")
                continue
            if not (is_finite_number(pp) and float(pp) > 0 and is_finite_number(tg) and float(tg) > 0):
                report.add_error("INVALID_TIMINGS", art, f"{cid}.{pid}: prompt_per_second/predicted_per_second must be positive finite")
                continue
            exp_pp = int(pn) / (float(pms) / 1000.0)
            exp_tg = int(gn) / (float(gms) / 1000.0)
            if abs(exp_pp - float(pp)) > max(0.5, exp_pp * 0.015):
                report.add_error("TIMING_MATH_MISMATCH", art, f"{cid}.{pid}: prompt_per_second={pp} vs expected {exp_pp:.4f}")
            if abs(exp_tg - float(tg)) > max(0.1, exp_tg * 0.015):
                report.add_error("TIMING_MATH_MISMATCH", art, f"{cid}.{pid}: predicted_per_second={tg} vs expected {exp_tg:.4f}")

            sum_pn += int(pn)
            sum_gn += int(gn)
            sum_pms += float(pms)
            sum_gms += float(gms)

            dn = pr.get("draft_n")
            da = pr.get("draft_n_accepted")
            dr = pr.get("draft_acceptance_rate")
            if is_speculative:
                if not (is_strict_int(dn) and is_strict_int(da) and int(dn) > 0 and 0 <= int(da) <= int(dn)):
                    report.add_error(
                        "INVALID_DRAFT_COUNTS",
                        art,
                        f"{cid}.{pid}: speculative config requires positive strict int draft_n and valid draft_n_accepted, got {dn!r}/{da!r}",
                    )
                else:
                    draft_ns.append(int(dn))
                    draft_accs.append(int(da))
                    exp_dr = int(da) / int(dn)
                    if not is_finite_number(dr) or abs(exp_dr - float(dr)) > 1e-4:
                        report.add_error("DRAFT_RATE_MISMATCH", art, f"{cid}.{pid}: draft_acceptance_rate={dr!r} vs {exp_dr:.6f}")
            elif req_spec == "none":
                if dn is not None or da is not None or dr is not None:
                    report.add_error(
                        "UNEXPECTED_DRAFT_COUNTS",
                        art,
                        f"{cid}.{pid}: non-speculative config must have null draft metrics, got {dn!r}/{da!r}/{dr!r}",
                    )

        if set(seen_pids) != set(EXPECTED_PROMPT_IDS):
            report.add_error("MISSING_PROMPTS", art, f"{cid}: prompt set mismatch {seen_pids}")

        ps = cfg.get("pooled_summary")
        if not isinstance(ps, dict):
            report.add_error("MISSING_POOLED_SUMMARY", art, f"{cid}: missing pooled_summary")
            continue
        if (
            not is_strict_int(ps.get("total_prompt_n"))
            or not is_strict_int(ps.get("total_predicted_n"))
            or int(ps["total_prompt_n"]) != sum_pn
            or int(ps["total_predicted_n"]) != sum_gn
        ):
            report.add_error("POOLED_MATH_MISMATCH", art, f"{cid}: pooled token totals disagree with prompt sum")
        if not is_finite_number(ps.get("total_prompt_ms")) or abs(float(ps["total_prompt_ms"]) - sum_pms) > 0.1:
            report.add_error("POOLED_MATH_MISMATCH", art, f"{cid}: total_prompt_ms disagrees with prompt sum")
        if not is_finite_number(ps.get("total_predicted_ms")) or abs(float(ps["total_predicted_ms"]) - sum_gms) > 0.1:
            report.add_error("POOLED_MATH_MISMATCH", art, f"{cid}: total_predicted_ms disagrees with prompt sum")
        if sum_pms > 0:
            exp_pooled_pp = sum_pn / (sum_pms / 1000.0)
            if not is_finite_number(ps.get("pooled_prompt_per_second")) or abs(float(ps["pooled_prompt_per_second"]) - exp_pooled_pp) > max(0.2, exp_pooled_pp * 0.005):
                report.add_error("POOLED_MATH_MISMATCH", art, f"{cid}: pooled_prompt_per_second mismatch")
        if sum_gms > 0:
            exp_pooled_tg = sum_gn / (sum_gms / 1000.0)
            if not is_finite_number(ps.get("pooled_predicted_per_second")) or abs(float(ps["pooled_predicted_per_second"]) - exp_pooled_tg) > max(0.05, exp_pooled_tg * 0.005):
                report.add_error("POOLED_MATH_MISMATCH", art, f"{cid}: pooled_predicted_per_second mismatch")
        if is_speculative:
            if len(draft_ns) != len(EXPECTED_PROMPT_IDS):
                report.add_error(
                    "POOLED_DRAFT_MISMATCH",
                    art,
                    f"{cid}: speculative config requires draft counts across all {len(EXPECTED_PROMPT_IDS)} prompts (got {len(draft_ns)})",
                )
            else:
                tot_dn = sum(draft_ns)
                tot_da = sum(draft_accs)
                ps_dn = ps.get("total_draft_n")
                ps_da = ps.get("total_draft_n_accepted")
                if not (is_strict_int(ps_dn) and is_strict_int(ps_da)) or int(ps_dn) != tot_dn or int(ps_da) != tot_da:
                    report.add_error("POOLED_DRAFT_MISMATCH", art, f"{cid}: pooled draft counts disagree with prompt sums")
                if tot_dn > 0:
                    exp_pdr = tot_da / tot_dn
                    if not is_finite_number(ps.get("pooled_draft_acceptance_rate")) or abs(float(ps["pooled_draft_acceptance_rate"]) - exp_pdr) > 1e-4:
                        report.add_error("POOLED_DRAFT_MISMATCH", art, f"{cid}: pooled_draft_acceptance_rate mismatch")
        elif req_spec == "none":
            if (
                ps.get("total_draft_n") is not None
                or ps.get("total_draft_n_accepted") is not None
                or ps.get("pooled_draft_acceptance_rate") is not None
            ):
                report.add_error("POOLED_DRAFT_MISMATCH", art, f"{cid}: non-speculative config must have null pooled draft fields")

    missing_cfgs = sorted(ALLOWED_STAGE2_CONFIGS - set(by_id.keys()))
    if missing_cfgs:
        report.add_error("MISSING_STAGE2_CONFIGS", art, f"Missing Stage 2 configs: {missing_cfgs}")

    comps = doc.get("causal_comparisons")
    comps_ok = 0
    seen_pairs: set[tuple[str, str]] = set()
    if not isinstance(comps, list) or not comps:
        report.add_error("MISSING_COMPARISONS", art, "causal_comparisons must be a non-empty list")
    else:
        for idx, comp in enumerate(comps):
            if not isinstance(comp, dict):
                report.add_error("INVALID_ROW", art, f"causal_comparisons[{idx}] must be an object")
                continue
            comp_id = comp.get("comparison_id", f"idx_{idx}")
            b_id = comp.get("baseline_config")
            c_id = comp.get("candidate_config")
            if not isinstance(b_id, str) or not isinstance(c_id, str):
                report.add_error("INVALID_COMPARISON", art, f"{comp_id}: baseline_config and candidate_config must be strings")
                continue
            if b_id == c_id:
                report.add_error("INVALID_COMPARISON", art, f"{comp_id}: self-comparison ({b_id} vs {c_id}) refused")
                continue
            if b_id not in ALLOWED_STAGE2_CONFIGS or c_id not in ALLOWED_STAGE2_CONFIGS:
                report.add_error("INVALID_COMPARISON", art, f"{comp_id}: unknown comparison configs ({b_id}, {c_id})")
                continue
            pair = (b_id, c_id)
            if pair in seen_pairs:
                report.add_error("DUPLICATE_COMPARISON", art, f"{comp_id}: duplicate comparison pair {pair}")
            seen_pairs.add(pair)
            base_cfg = by_id.get(b_id)
            cand_cfg = by_id.get(c_id)
            c_status = comp.get("status")
            if c_status == "ok":
                comps_ok += 1
                if not base_cfg or base_cfg.get("status") != "ok" or not cand_cfg or cand_cfg.get("status") != "ok":
                    report.add_error("INVALID_COMPARISON", art, f"{comp_id}: status='ok' but baseline/candidate config is not ok")
                    continue
                b_tps = comp.get("baseline_pooled_tg_tps")
                c_tps = comp.get("candidate_pooled_tg_tps")
                ratio = comp.get("speedup_ratio")
                delta = comp.get("delta_pct")
                if not all(is_finite_number(v) for v in (b_tps, c_tps, ratio, delta)) or float(b_tps) <= 0:
                    report.add_error("INVALID_COMPARISON_MATH", art, f"{comp_id}: non-finite or non-positive comparison values")
                    continue
                actual_b = float(base_cfg["pooled_summary"]["pooled_predicted_per_second"])
                actual_c = float(cand_cfg["pooled_summary"]["pooled_predicted_per_second"])
                if abs(float(b_tps) - actual_b) > 1e-3 or abs(float(c_tps) - actual_c) > 1e-3:
                    report.add_error("COMPARISON_REF_MISMATCH", art, f"{comp_id}: baseline/candidate tok/s does not match config pooled_summary")
                exp_ratio = actual_c / actual_b
                exp_delta = ((actual_c - actual_b) / actual_b) * 100.0
                if abs(float(ratio) - exp_ratio) > 1e-4:
                    report.add_error("SPEEDUP_RATIO_MISMATCH", art, f"{comp_id}: speedup_ratio={ratio} disagrees with {actual_c}/{actual_b}={exp_ratio:.6f}")
                if abs(float(delta) - exp_delta) > 0.05:
                    report.add_error("DELTA_PCT_MISMATCH", art, f"{comp_id}: delta_pct={delta} disagrees with expected {exp_delta:.3f}")

                pp_ratios = comp.get("per_prompt_speedup_ratios")
                if not isinstance(pp_ratios, dict) or set(pp_ratios.keys()) != set(EXPECTED_PROMPT_IDS):
                    report.add_error(
                        "PER_PROMPT_RATIO_MISMATCH",
                        art,
                        f"{comp_id}: per_prompt_speedup_ratios must cover all {list(EXPECTED_PROMPT_IDS)}",
                    )
                else:
                    b_map = {p["prompt_id"]: float(p["predicted_per_second"]) for p in base_cfg.get("prompts", []) if p.get("status") == "ok"}
                    c_map = {p["prompt_id"]: float(p["predicted_per_second"]) for p in cand_cfg.get("prompts", []) if p.get("status") == "ok"}
                    for pid, pratio in pp_ratios.items():
                        if pid not in b_map or pid not in c_map or not is_finite_number(pratio):
                            report.add_error("PER_PROMPT_RATIO_MISMATCH", art, f"{comp_id}.{pid}: invalid per-prompt ratio")
                            continue
                        exp_pr = c_map[pid] / b_map[pid]
                        if abs(float(pratio) - exp_pr) > 1e-4:
                            report.add_error("PER_PROMPT_RATIO_MISMATCH", art, f"{comp_id}.{pid}: ratio={pratio} vs expected {exp_pr:.6f}")
            elif c_status == "unavailable":
                if base_cfg and base_cfg.get("status") == "ok" and cand_cfg and cand_cfg.get("status") == "ok":
                    report.add_error("INVALID_COMPARISON", art, f"{comp_id}: marked unavailable despite both configs ok")
            else:
                report.add_error("INVALID_STATUS", art, f"{comp_id}: invalid comparison status={c_status!r}")

        missing_pairs = sorted(EXPECTED_STAGE2_COMPARISONS - seen_pairs)
        if missing_pairs:
            report.add_error("MISSING_COMPARISONS", art, f"Missing required causal comparison pairs: {missing_pairs}")

    summary["configs_total"] = len(by_id)
    summary["configs_ok"] = ok_count
    summary["comparisons_ok"] = comps_ok
    return summary


def _verify_stage3(doc: Any, report: VerificationReport) -> dict[str, Any]:
    art = "stage3_tool_eval_short.json"
    summary: dict[str, Any] = {"models_total": 0, "models_ok": 0}
    if not isinstance(doc, dict):
        report.add_error("SCHEMA_ROOT", art, "Root must be a JSON object")
        return summary
    if doc.get("stage") != "stage3_tool_eval_short":
        report.add_error("STAGE_MISMATCH", art, f"Unexpected stage={doc.get('stage')!r}")
    if doc.get("suite") != "short":
        report.add_error("SUITE_MISMATCH", art, f"Expected suite='short', got {doc.get('suite')!r}")
    if not is_strict_int(doc.get("seed")) or int(doc["seed"]) != 42:
        report.add_error("SEED_MISMATCH", art, f"Expected seed=42, got {doc.get('seed')!r}")

    models = doc.get("models")
    if not isinstance(models, list):
        report.add_error("INVALID_FIELD", art, "models must be a list")
        return summary

    seen: set[str] = set()
    ok_count = 0
    for idx, rec in enumerate(models):
        if not isinstance(rec, dict):
            report.add_error("INVALID_ROW", art, f"models[{idx}] must be an object")
            continue
        mid = rec.get("model_id")
        if not isinstance(mid, str) or mid not in ALLOWED_STAGE3_MODELS:
            report.add_error("UNEXPECTED_MODEL_ID", art, f"models[{idx}]: model_id {mid!r} not in Stage 3 allowlist")
            continue
        if mid in seen:
            report.add_error("DUPLICATE_MODEL_ID", art, f"Duplicate model_id {mid!r}")
        seen.add(mid)
        _check_sanitized_model_path(rec.get("model_path"), art, mid, report)
        _verify_vram_hygiene(rec, art, mid, report)

        status = rec.get("status")
        if status == "error":
            if not isinstance(rec.get("error"), str) or not rec["error"].strip():
                report.add_error("MISSING_ERROR_DETAIL", art, f"{mid}: status='error' must include error detail")
            continue
        if status != "ok":
            report.add_error("INVALID_STATUS", art, f"{mid}: invalid status={status!r}")
            continue

        ok_count += 1
        if not is_strict_int(rec.get("exit_code")) or int(rec["exit_code"]) != 0:
            report.add_error("INVALID_EXIT_CODE", art, f"{mid}: exit_code must be strict int 0 when status='ok', got {rec.get('exit_code')!r}")

        srv_ctx = rec.get("server_ctx_size")
        es = rec.get("effective_settings")
        if not isinstance(es, dict):
            report.add_error("MISSING_EFFECTIVE_SETTINGS", art, f"{mid}: missing effective_settings object")
        else:
            if es.get("fallback_detected") is not False:
                report.add_error("SILENT_FALLBACK_DETECTED", art, f"{mid}: effective_settings.fallback_detected must be false")
            if is_strict_int(srv_ctx) and (not is_strict_int(es.get("n_ctx")) or int(es["n_ctx"]) != int(srv_ctx)):
                report.add_error("CTX_SIZE_MISMATCH", art, f"{mid}: effective_settings.n_ctx={es.get('n_ctx')!r} != server_ctx_size={srv_ctx!r}")

        total = rec.get("scenarios_total")
        passed = rec.get("scenarios_passed")
        partial = rec.get("scenarios_partial", 0)
        failed = rec.get("scenarios_failed")
        pass_rate = rec.get("pass_rate")
        total_points = rec.get("total_points")
        max_points = rec.get("max_points")
        points_rate = rec.get("points_rate")
        if not (
            is_strict_int(total) and int(total) == 15
            and is_strict_int(passed) and int(passed) >= 0
            and is_strict_int(partial) and int(partial) >= 0
            and is_strict_int(failed) and int(failed) >= 0
        ):
            report.add_error("INVALID_SCENARIO_COUNTS", art, f"{mid}: invalid scenario totals (expected scenarios_total=15)")
            continue
        if int(passed) + int(partial) + int(failed) != int(total):
            report.add_error(
                "PASS_COUNT_MISMATCH",
                art,
                f"{mid}: passed({passed}) + partial({partial}) + failed({failed}) != total({total})",
            )
        exp_rate = int(passed) / int(total)
        if not is_finite_number(pass_rate) or abs(float(pass_rate) - exp_rate) > 1e-4:
            report.add_error("PASS_RATE_MISMATCH", art, f"{mid}: pass_rate={pass_rate!r} disagrees with {passed}/{total}={exp_rate:.6f}")

        points_valid = (
            is_strict_int(total_points)
            and is_strict_int(max_points)
            and int(max_points) > 0
            and 0 <= int(total_points) <= int(max_points)
        )
        if not points_valid:
            report.add_error("INVALID_POINTS", art, f"{mid}: invalid total_points={total_points!r} / max_points={max_points!r}")
        else:
            exp_prate = int(total_points) / int(max_points)
            if not is_finite_number(points_rate) or abs(float(points_rate) - exp_prate) > 1e-4:
                report.add_error("POINTS_RATE_MISMATCH", art, f"{mid}: points_rate={points_rate!r} disagrees with {total_points}/{max_points}={exp_prate:.6f}")

            overall_score = rec.get("overall_score")
            exp_score = round(100.0 * int(total_points) / int(max_points), 2)
            if not is_finite_number(overall_score) or float(overall_score) < 0.0 or float(overall_score) > 100.0:
                report.add_error("INVALID_SCORE", art, f"{mid}: overall_score={overall_score!r} must be finite in [0, 100]")
            elif abs(float(overall_score) - exp_score) > 0.05:
                report.add_error(
                    "OVERALL_SCORE_MISMATCH",
                    art,
                    f"{mid}: overall_score={overall_score} disagrees with expected {exp_score:.2f} ({total_points}/{max_points})",
                )

            tool_acc = rec.get("tool_accuracy")
            if not is_finite_number(tool_acc) or abs(float(tool_acc) - exp_prate) > 1e-4:
                report.add_error(
                    "TOOL_ACCURACY_MISMATCH",
                    art,
                    f"{mid}: tool_accuracy={tool_acc!r} disagrees with expected {exp_prate:.6f}",
                )

        avg_tps = rec.get("avg_decode_tps")
        if not is_finite_number(avg_tps) or float(avg_tps) <= 0.0:
            report.add_error("INVALID_DECODE_TPS", art, f"{mid}: avg_decode_tps={avg_tps!r} must be a positive finite number")

        wall_s = rec.get("total_wall_seconds")
        if not is_finite_number(wall_s) or float(wall_s) <= 0.0:
            report.add_error("INVALID_WALL_SECONDS", art, f"{mid}: total_wall_seconds={wall_s!r} must be a positive finite number")

        sc_list = rec.get("scenario_results")
        if not isinstance(sc_list, list) or len(sc_list) != int(total):
            report.add_error("SCENARIO_LIST_MISMATCH", art, f"{mid}: len(scenario_results) != scenarios_total")
        else:
            seen_sids: set[str] = set()
            actual_passed = 0
            actual_partial = 0
            actual_failed = 0
            actual_pts = 0
            expected_pts_map = {"pass": 2, "partial": 1, "fail": 0}
            for sidx, s in enumerate(sc_list):
                if not isinstance(s, dict):
                    report.add_error("INVALID_ROW", art, f"{mid}: scenario_results[{sidx}] must be an object")
                    continue
                sid = s.get("id")
                if not isinstance(sid, str) or not sid.strip():
                    report.add_error("INVALID_SCENARIO_ID", art, f"{mid}: scenario_results[{sidx}] missing non-empty id")
                elif sid in seen_sids:
                    report.add_error("DUPLICATE_SCENARIO_ID", art, f"{mid}: duplicate scenario id {sid!r}")
                else:
                    seen_sids.add(sid)

                s_status = s.get("status")
                if s_status not in expected_pts_map:
                    report.add_error("SCENARIO_CONSISTENCY_MISMATCH", art, f"{mid}.{sid}: invalid scenario status={s_status!r}")
                    continue
                if s_status == "pass":
                    actual_passed += 1
                elif s_status == "partial":
                    actual_partial += 1
                else:
                    actual_failed += 1

                s_passed = s.get("passed")
                if not isinstance(s_passed, bool) or s_passed is not (s_status == "pass"):
                    report.add_error(
                        "SCENARIO_CONSISTENCY_MISMATCH",
                        art,
                        f"{mid}.{sid}: passed={s_passed!r} inconsistent with status={s_status!r}",
                    )
                s_pts = s.get("points")
                exp_s_pts = expected_pts_map[s_status]
                if not is_strict_int(s_pts) or int(s_pts) != exp_s_pts:
                    report.add_error(
                        "SCENARIO_CONSISTENCY_MISMATCH",
                        art,
                        f"{mid}.{sid}: points={s_pts!r} inconsistent with status={s_status!r} (expected {exp_s_pts})",
                    )
                else:
                    actual_pts += int(s_pts)
                s_score = s.get("score")
                exp_s_score = exp_s_pts / 2.0
                if not is_finite_number(s_score) or abs(float(s_score) - exp_s_score) > 1e-4:
                    report.add_error(
                        "SCENARIO_CONSISTENCY_MISMATCH",
                        art,
                        f"{mid}.{sid}: score={s_score!r} inconsistent with status={s_status!r} (expected {exp_s_score})",
                    )
                s_dur = s.get("duration_seconds")
                if s_dur is not None and (not is_finite_number(s_dur) or float(s_dur) < 0.0):
                    report.add_error("INVALID_TIMINGS", art, f"{mid}.{sid}: duration_seconds={s_dur!r} invalid")

            if len(seen_sids) != int(total):
                report.add_error("DUPLICATE_SCENARIO_ID", art, f"{mid}: expected {total} unique scenario IDs, got {len(seen_sids)}")
            if actual_passed != int(passed) or actual_partial != int(partial) or actual_failed != int(failed):
                report.add_error(
                    "PASS_COUNT_MISMATCH",
                    art,
                    f"{mid}: scenario_results ({actual_passed}/{actual_partial}/{actual_failed}) != ({passed}/{partial}/{failed})",
                )
            if points_valid and actual_pts != int(total_points):
                report.add_error("POINTS_MISMATCH", art, f"{mid}: sum(points)={actual_pts} != total_points={total_points}")

        fb = rec.get("failure_breakdown")
        non_pass = int(partial) + int(failed)
        if not isinstance(fb, dict) or not all(is_strict_int(v) and int(v) >= 0 for v in fb.values()):
            report.add_error("INVALID_FAILURE_BREAKDOWN", art, f"{mid}: failure_breakdown must map reason -> non-negative int")
        elif sum(int(v) for v in fb.values()) != non_pass:
            report.add_error("FAILURE_BREAKDOWN_MISMATCH", art, f"{mid}: sum(failure_breakdown) != non_pass({non_pass})")

    missing = sorted(ALLOWED_STAGE3_MODELS - seen)
    if missing:
        report.add_error("MISSING_STAGE3_MODELS", art, f"Missing Stage 3 models: {missing}")
    summary["models_total"] = len(seen)
    summary["models_ok"] = ok_count
    return summary


def _verify_cross_receipt_parity(loaded: dict[str, Any], report: VerificationReport) -> None:
    """Ensure gpu_name, driver_version, llama_cpp_build, and commits match across all receipts."""
    env_doc = loaded.get("environment.json")
    if not isinstance(env_doc, dict):
        return
    hw = env_doc.get("hardware")
    rt = env_doc.get("runtime")
    if not isinstance(hw, dict) or not isinstance(rt, dict):
        return

    env_gpu = hw.get("gpu_name")
    env_driver = hw.get("driver_version")
    env_build = rt.get("llama_cpp_build")
    env_commit = rt.get("llama_cpp_commit")
    env_teb_commit = rt.get("tool_eval_bench_commit")

    for fname in ("stage1_llama_bench.json", "stage2_causal_speculation.json", "stage3_tool_eval_short.json"):
        doc = loaded.get(fname)
        if not isinstance(doc, dict):
            continue
        if isinstance(env_gpu, str) and doc.get("gpu_name") != env_gpu:
            report.add_error(
                "CROSS_RECEIPT_PARITY_MISMATCH",
                fname,
                f"gpu_name={doc.get('gpu_name')!r} disagrees with environment.json ({env_gpu!r})",
            )
        if isinstance(env_driver, str) and doc.get("driver_version") != env_driver:
            report.add_error(
                "CROSS_RECEIPT_PARITY_MISMATCH",
                fname,
                f"driver_version={doc.get('driver_version')!r} disagrees with environment.json ({env_driver!r})",
            )
        if is_strict_int(env_build) and (not is_strict_int(doc.get("llama_cpp_build")) or int(doc["llama_cpp_build"]) != int(env_build)):
            report.add_error(
                "CROSS_RECEIPT_PARITY_MISMATCH",
                fname,
                f"llama_cpp_build={doc.get('llama_cpp_build')!r} disagrees with environment.json ({env_build!r})",
            )
        if isinstance(env_commit, str) and doc.get("llama_cpp_commit") != env_commit:
            report.add_error(
                "CROSS_RECEIPT_PARITY_MISMATCH",
                fname,
                f"llama_cpp_commit={doc.get('llama_cpp_commit')!r} disagrees with environment.json ({env_commit!r})",
            )
        if fname == "stage3_tool_eval_short.json" and isinstance(env_teb_commit, str) and env_teb_commit.strip():
            if doc.get("tool_eval_bench_commit") != env_teb_commit:
                report.add_error(
                    "CROSS_RECEIPT_PARITY_MISMATCH",
                    fname,
                    f"tool_eval_bench_commit={doc.get('tool_eval_bench_commit')!r} disagrees with environment.json ({env_teb_commit!r})",
                )


def verify_results_directory(
    results_dir: Path,
    prompts_file: Path,
    allowed_root: Path | None = None,
    extra_forbidden: tuple[str, ...] = (),
) -> VerificationReport:
    """Verify all 4 benchmark receipt files deterministically."""
    report = VerificationReport()
    try:
        res_dir = validate_safe_path(results_dir, allowed_root=allowed_root)
        p_file = validate_safe_path(prompts_file, allowed_root=allowed_root)
    except ValueError as exc:
        report.add_error("PATH_TRAVERSAL_REFUSED", "paths", str(exc))
        return report

    if not res_dir.is_dir():
        report.add_error("MISSING_RESULTS_DIR", str(results_dir), f"Results directory does not exist: {res_dir}")
        return report
    if not p_file.is_file():
        report.add_error("MISSING_PROMPTS_FILE", str(prompts_file), f"Prompts file does not exist: {p_file}")
        return report

    try:
        prompts_expected = load_prompts_from_markdown(p_file)
    except Exception as exc:
        report.add_error("INVALID_PROMPTS_FILE", p_file.name, str(exc))
        return report

    loaded: dict[str, Any] = {}
    for fname in REQUIRED_RECEIPTS:
        fpath = res_dir / fname
        if not fpath.is_file():
            report.add_error("MISSING_RECEIPT", fname, f"Required benchmark receipt missing: {fname}")
            continue
        report.checked_files.append(fname)
        try:
            doc = load_strict_json(fpath)
        except Utf8BomError as exc:
            report.add_error("UTF8_BOM_DETECTED", fname, str(exc))
            continue
        except DuplicateJsonKeyError as exc:
            report.add_error("DUPLICATE_JSON_KEY", fname, str(exc))
            continue
        except Exception as exc:
            report.add_error("MALFORMED_JSON", fname, f"Failed to parse JSON strictly: {exc}")
            continue
        _scan_payload_hygiene(doc, fname, report, extra_forbidden=extra_forbidden)
        loaded[fname] = doc

    if "environment.json" in loaded:
        _verify_environment(loaded["environment.json"], report)
    if "stage1_llama_bench.json" in loaded:
        report.summary["stage1"] = _verify_stage1(loaded["stage1_llama_bench.json"], report)
    if "stage2_causal_speculation.json" in loaded:
        report.summary["stage2"] = _verify_stage2(loaded["stage2_causal_speculation.json"], prompts_expected, report)
    if "stage3_tool_eval_short.json" in loaded:
        report.summary["stage3"] = _verify_stage3(loaded["stage3_tool_eval_short.json"], report)
    _verify_cross_receipt_parity(loaded, report)

    return report


def summarize_results(results_dir: Path, prompts_file: Path, allowed_root: Path | None = None) -> dict[str, Any]:
    """Produce a concise verified summary across Stages 1, 2, and 3."""
    report = verify_results_directory(results_dir, prompts_file, allowed_root=allowed_root)
    if not report.ok:
        raise ValueError(f"Refusing to summarize unverified results ({len(report.findings)} errors).")
    res_dir = validate_safe_path(results_dir, allowed_root=allowed_root)
    env_doc = load_strict_json(res_dir / "environment.json")
    s1 = load_strict_json(res_dir / "stage1_llama_bench.json")
    s2 = load_strict_json(res_dir / "stage2_causal_speculation.json")
    s3 = load_strict_json(res_dir / "stage3_tool_eval_short.json")

    return {
        "verified": True,
        "gpu": env_doc["hardware"]["gpu_name"],
        "driver": env_doc["hardware"]["driver_version"],
        "llama_cpp_build": env_doc["runtime"]["llama_cpp_build"],
        "llama_cpp_commit": env_doc["runtime"]["llama_cpp_commit"],
        "stage1_models": [
            {
                "model_id": m["model_id"],
                "status": m["status"],
                "weight_size_gib": m["weight_size_gib"],
                "pp512_tps": m["pp512"]["avg_ts"] if m.get("pp512") else None,
                "tg128_tps": m["tg128"]["avg_ts"] if m.get("tg128") else None,
                "vram_peak_mib": m.get("vram_peak_mib"),
            }
            for m in s1["models"]
        ],
        "stage2_comparisons": [
            {
                "comparison_id": c["comparison_id"],
                "status": c["status"],
                "baseline_pooled_tg_tps": c["baseline_pooled_tg_tps"],
                "candidate_pooled_tg_tps": c["candidate_pooled_tg_tps"],
                "speedup_ratio": c["speedup_ratio"],
                "delta_pct": c["delta_pct"],
            }
            for c in s2["causal_comparisons"]
        ],
        "stage3_tool_eval": [
            {
                "model_id": m["model_id"],
                "status": m["status"],
                "scenarios_passed": m["scenarios_passed"],
                "scenarios_total": m["scenarios_total"],
                "pass_rate": m["pass_rate"],
                "overall_score": m["overall_score"],
                "avg_decode_tps": m["avg_decode_tps"],
            }
            for m in s3["models"]
        ],
    }
