"""Reproducible 3-stage local GPU benchmark runner for llama.cpp and tool-eval-bench.

Zero personal paths are hardcoded in this module. Pass binary directories,
model manifest paths, and output directories explicitly on the CLI.
All local inference servers bind strictly to 127.0.0.1 and are torn down
after every configuration with nvidia-smi idle VRAM verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

LOOPBACK_HOST = "127.0.0.1"
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
ALLOWED_HTTP_SCHEMES = frozenset({"http", "https"})
IDLE_VRAM_THRESHOLD_MIB = 3000.0
SCHEMA_VERSION = "1.0.0"
LOGGER = logging.getLogger(__name__)

# Strict public-safe allowlist of benchmarked model IDs and their GGUF filenames.
PUBLIC_SAFE_MODEL_ALLOWLIST: dict[str, frozenset[str]] = {
    "Qwen3.8-27B-Q5_K_P": frozenset({
        "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
    }),
    "GPT-OSS-20B-MXFP4": frozenset({
        "GPT-OSS-20B-Uncensored-HauhauCS-MXFP4-Aggressive.gguf",
    }),
    "Nemotron-3.5-Bolt-E4B-BF16": frozenset({
        "NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf",
        "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf",
    }),
    "Gemma-4-E4B-Q8_K_P": frozenset({
        "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf",
    }),
    "Nanbeige4.3-33B-IQ4_XS": frozenset({
        "Nanbeige_Nanbeige4.3-33B-IQ4_XS.gguf",
    }),
    "flint-UD-Q3_K_XL": frozenset({
        "flint-UD-Q3_K_XL.gguf",
    }),
}

FORBIDDEN_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "private",
    "restricted",
    "confidential",
    "internal-only",
    "excluded",
)

PROMPT_SECTION_MAP = {
    "1. Prose / research-planning workload": "prompt_1_prose",
    "2. Structured generation workload": "prompt_2_structured",
    "3. Coding / problem-solving workload": "prompt_3_coding",
}

WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)
POSIX_USER_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise ValueError("HTTP redirect refused on loopback benchmark endpoint.")


def _http_opener():
    return build_opener(ProxyHandler({}), _NoRedirect())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_text(text: str, extra_roots: list[str] | None = None) -> str:
    """Scrub local host paths and normalize to printable ASCII."""
    out = text or ""
    if extra_roots:
        for root in sorted((r for r in extra_roots if r), key=len, reverse=True):
            out = out.replace(root, "<LOCAL_PATH>")
            out = out.replace(root.replace("\\", "/"), "<LOCAL_PATH>")
    out = WIN_USER_PATH_RE.sub("<USER_HOME>", out)
    out = POSIX_USER_PATH_RE.sub("<USER_HOME>", out)
    out = out.replace("\u2014", "-").replace("\u2013", "-")
    return out.encode("ascii", errors="replace").decode("ascii")


def load_prompts_from_markdown(prompts_path: Path) -> dict[str, dict[str, Any]]:
    """Parse the 3 canonical benchmark prompts and compute deterministic SHA-256 digests."""
    text = prompts_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    sections: dict[str, list[str]] = {}
    current_key: str | None = None
    for line in lines:
        if line.startswith("## "):
            heading = line[3:].strip()
            current_key = PROMPT_SECTION_MAP.get(heading)
            if current_key is not None:
                sections[current_key] = []
            continue
        if current_key is not None:
            sections[current_key].append(line)

    result: dict[str, dict[str, Any]] = {}
    for heading, pid in PROMPT_SECTION_MAP.items():
        if pid not in sections:
            raise ValueError(f"Missing required prompt section in {prompts_path}: {heading}")
        paragraphs = [p.strip() for p in "\n".join(sections[pid]).split("\n\n") if p.strip()]
        if not paragraphs:
            raise ValueError(f"Empty prompt body for section: {heading}")
        prompt_text = paragraphs[0]
        result[pid] = {
            "title": heading,
            "text": prompt_text,
            "char_len": len(prompt_text),
            "sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        }
    return result


def query_nvidia_smi() -> dict[str, Any]:
    """Read current GPU name, driver, VRAM usage, and temperature via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    return {
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "vram_total_mib": float(parts[2]),
        "vram_used_mib": float(parts[3]),
        "temp_c": float(parts[4]),
    }


def wait_for_gpu_idle(threshold_mib: float = IDLE_VRAM_THRESHOLD_MIB, timeout_s: float = 45.0) -> dict[str, Any]:
    """Wait until GPU VRAM drops below the idle threshold."""
    deadline = time.monotonic() + timeout_s
    last = query_nvidia_smi()
    while last["vram_used_mib"] >= threshold_mib and time.monotonic() < deadline:
        time.sleep(0.5)
        last = query_nvidia_smi()
    if last["vram_used_mib"] >= threshold_mib:
        raise RuntimeError(
            f"GPU VRAM did not return below {threshold_mib:.0f} MiB (observed {last['vram_used_mib']:.0f} MiB)."
        )
    return last


class GpuMonitor:
    """Background nvidia-smi poller capturing peak VRAM and GPU temperature during a run."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_vram_mib: float = 0.0
        self.peak_temp_c: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                sample = query_nvidia_smi()
                if sample["vram_used_mib"] > self.peak_vram_mib:
                    self.peak_vram_mib = sample["vram_used_mib"]
                if sample["temp_c"] > self.peak_temp_c:
                    self.peak_temp_c = sample["temp_c"]
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
                LOGGER.debug("nvidia-smi poll sample skipped: %s", exc)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuMonitor":
        sample = query_nvidia_smi()
        self.peak_vram_mib = sample["vram_used_mib"]
        self.peak_temp_c = sample["temp_c"]
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def build_exec_env(bin_dir: Path, cuda_dll_dir: Path | None = None) -> dict[str, str]:
    """Construct clean subprocess environment with optional CUDA DLL directory prepended."""
    env = dict(os.environ)
    prepend: list[str] = [str(bin_dir)]
    if cuda_dll_dir is not None:
        prepend.insert(0, str(cuda_dll_dir))
    env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["PYTHONUTF8"] = "1"
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def verify_cuda_backend(llama_bench_exe: Path, env: dict[str, str]) -> dict[str, Any]:
    """Confirm llama.cpp loads CUDA0 rather than silently falling back to CPU."""
    proc = subprocess.run(
        [str(llama_bench_exe), "--list-devices"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    cuda_line = ""
    for line in combined.splitlines():
        if "CUDA0:" in line:
            cuda_line = line.strip()
            break
    if not cuda_line:
        raise RuntimeError(
            "CUDA0 was not detected by llama-bench --list-devices. "
            "Pass --cuda-dll-dir pointing to cudart64/cublas64 runtime DLLs."
        )
    cc_match = re.search(r"compute capability\s+([0-9.]+)", combined)
    return {
        "cuda_device_line": sanitize_text(cuda_line),
        "compute_capability": cc_match.group(1) if cc_match else None,
    }


def detect_llama_version(llama_server_exe: Path, env: dict[str, str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(llama_server_exe), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    version_line = ""
    build_num: int | None = None
    commit: str | None = None
    for line in combined.splitlines():
        if "version:" in line.lower():
            version_line = line.strip()
            m_build = re.search(r"build\s+(\d+)", line)
            m_commit = re.search(r"commit\s+([0-9a-fA-F]+)", line)
            if m_build:
                build_num = int(m_build.group(1))
            if m_commit:
                commit = m_commit.group(1)
            break
    return {
        "version_line": sanitize_text(version_line),
        "build_number": build_num,
        "commit": commit,
    }


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LOOPBACK_HOST, 0))
        return int(sock.getsockname()[1])


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}")
        out[key] = val
    return out


def _loads_strict_json(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_duplicate_keys,
    )


def validate_loopback_url(url: str) -> str:
    """Refuse non-HTTP(S) schemes (e.g. file://, ftp://) and non-loopback hosts."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    if scheme not in ALLOWED_HTTP_SCHEMES:
        raise ValueError(f"Refused non-HTTP(S) URL scheme on loopback client: {parsed.scheme!r}")
    if hostname not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Refused non-loopback URL host on loopback client: {parsed.hostname!r}")
    return url


def validate_model_entry(entry: dict[str, Any], deny_patterns: tuple[str, ...] = ()) -> None:
    """Enforce PUBLIC_SAFE_MODEL_ALLOWLIST and FORBIDDEN_MODEL_SUBSTRINGS before execution."""
    if not isinstance(entry, dict):
        raise ValueError("Model manifest entry must be a dict.")
    model_id = entry.get("model_id")
    raw_path = entry.get("path")
    raw_drafter = entry.get("drafter_path")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"Invalid model_id in manifest: {model_id!r}")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Invalid model path for {model_id!r}: {raw_path!r}")

    forbidden = tuple(tok.lower() for tok in (FORBIDDEN_MODEL_SUBSTRINGS + tuple(deny_patterns)) if tok)
    fields_to_scan = [model_id, raw_path]
    if raw_drafter is not None:
        if not isinstance(raw_drafter, str) or not raw_drafter.strip():
            raise ValueError(f"Invalid drafter_path for {model_id!r}: {raw_drafter!r}")
        fields_to_scan.append(raw_drafter)
    for field_val in fields_to_scan:
        low = field_val.lower()
        for bad in forbidden:
            if bad in low:
                raise ValueError(f"Refused model entry matching forbidden token {bad!r}: {model_id!r}")

    allowed_files = PUBLIC_SAFE_MODEL_ALLOWLIST.get(model_id)
    if allowed_files is None:
        raise ValueError(f"Refused unlisted model_id not in PUBLIC_SAFE_MODEL_ALLOWLIST: {model_id!r}")

    model_fname = Path(raw_path).name
    if model_fname not in allowed_files:
        raise ValueError(
            f"Refused unlisted model filename {model_fname!r} for {model_id!r}"
        )
    if raw_drafter is not None:
        drafter_fname = Path(raw_drafter).name
        if drafter_fname not in allowed_files:
            raise ValueError(
                f"Refused unlisted drafter filename {drafter_fname!r} for {model_id!r}"
            )


def validate_models_manifest(manifest: dict[str, Any], deny_patterns: tuple[str, ...] = ()) -> None:
    """Validate all stage model entries in a manifest against the public-safe allowlist."""
    if not isinstance(manifest, dict):
        raise ValueError("Models manifest root must be a JSON object.")
    for key in ("stage1_models", "stage3_models"):
        entries = manifest.get(key)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Manifest key {key!r} must be a non-empty list.")
        for entry in entries:
            validate_model_entry(entry, deny_patterns=deny_patterns)


def http_get_json(url: str, timeout_s: float = 15.0) -> dict[str, Any]:
    validate_loopback_url(url)
    req = Request(url, method="GET")
    with _http_opener().open(req, timeout=timeout_s) as resp:
        return _loads_strict_json(resp.read().decode("utf-8"))


def http_get_text(url: str, timeout_s: float = 15.0) -> str:
    validate_loopback_url(url)
    req = Request(url, method="GET")
    with _http_opener().open(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    validate_loopback_url(url)
    body = json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with _http_opener().open(req, timeout=timeout_s) as resp:
        return _loads_strict_json(resp.read().decode("utf-8"))


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                val = float(parts[-1])
                if math.isfinite(val):
                    out[parts[0]] = val
            except ValueError:
                continue
    return out


def parse_server_startup_log(log_text: str, props: dict[str, Any] | None) -> dict[str, Any]:
    """Extract verified effective runtime parameters and detect any silent fallback."""
    offloaded_layers: int | None = None
    total_layers: int | None = None
    m_off = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", log_text, re.IGNORECASE)
    if m_off:
        offloaded_layers = int(m_off.group(1))
        total_layers = int(m_off.group(2))
    else:
        m_rep = re.search(r"offloading\s+(\d+)\s+repeating\s+layers\s+to\s+GPU", log_text, re.IGNORECASE)
        if m_rep:
            rep_layers = int(m_rep.group(1))
            has_output = bool(re.search(r"offloading\s+output\s+layer\s+to\s+GPU", log_text, re.IGNORECASE))
            offloaded_layers = rep_layers + (1 if has_output else 0)
            m_tot = re.search(r"\bn_layer\s*=\s*(\d+)", log_text)
            if m_tot:
                total_layers = int(m_tot.group(1)) + 1

    def _strict_int(v: Any) -> int | None:
        return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

    n_ctx_actual: int | None = None
    n_batch_actual: int | None = None
    n_ubatch_actual: int | None = None
    if isinstance(props, dict):
        default_gen = props.get("default_generation_settings")
        if isinstance(default_gen, dict):
            n_ctx_actual = _strict_int(default_gen.get("n_ctx"))
            n_batch_actual = _strict_int(default_gen.get("n_batch"))
            n_ubatch_actual = _strict_int(default_gen.get("n_ubatch"))
        if n_ctx_actual is None:
            n_ctx_actual = _strict_int(props.get("n_ctx"))
        if n_batch_actual is None:
            n_batch_actual = _strict_int(props.get("n_batch"))
        if n_ubatch_actual is None:
            n_ubatch_actual = _strict_int(props.get("n_ubatch"))

    # Match both legacy llama_context: prefixes and b13121 function-scoped init:/context: prefixes.
    m_ctx = re.search(r"(?:llama_context|init|context):\s+n_ctx(?:\s*\([^)]*\))?\s*=\s*(\d+)", log_text)
    if m_ctx and n_ctx_actual is None:
        n_ctx_actual = int(m_ctx.group(1))
    m_batch = re.search(r"(?:llama_context|init|context):\s+n_batch\s*=\s*(\d+)", log_text)
    if m_batch:
        n_batch_actual = int(m_batch.group(1))
    m_ubatch = re.search(r"(?:llama_context|init|context):\s+n_ubatch\s*=\s*(\d+)", log_text)
    if m_ubatch:
        n_ubatch_actual = int(m_ubatch.group(1))

    fa_line = ""
    m_fa = re.search(r"(?:llama_context|init|context):\s+flash_attn\s*=\s*([^\r\n]+)", log_text)
    if m_fa:
        fa_line = m_fa.group(1).strip()

    spec_lines: list[str] = []
    fallback_lines: list[str] = []
    for raw in log_text.splitlines():
        low = raw.lower()
        if any(tok in low for tok in ("speculative", "draft", "mtp", "dflash", "nextn")):
            if len(spec_lines) < 12:
                spec_lines.append(sanitize_text(raw.strip())[:220])
        if any(tok in low for tok in ("fallback", "failed to load draft", "not compatible", "incompatible", "cannot use speculative", "disabling speculative", "not supported")):
            if len(fallback_lines) < 8:
                fallback_lines.append(sanitize_text(raw.strip())[:220])

    spec_active = any(
        ("speculative decoding" in ln.lower() and "disabled" not in ln.lower() and "none" not in ln.lower())
        or ("common_speculative_init_result: creating" in ln.lower())
        or ("common_speculative_impl_draft_" in ln.lower())
        or ("adding speculative implementation" in ln.lower())
        or ("draft acceptance =" in ln.lower())
        or ("draft model" in ln.lower() and "loaded" in ln.lower())
        for ln in spec_lines
    )

    return {
        "n_ctx": n_ctx_actual,
        "n_batch": n_batch_actual,
        "n_ubatch": n_ubatch_actual,
        "flash_attn": fa_line or None,
        "offloaded_layers": offloaded_layers,
        "total_layers": total_layers,
        "speculative_active_from_log": spec_active,
        "fallback_detected": len(fallback_lines) > 0,
        "fallback_lines": fallback_lines,
        "spec_log_highlights": spec_lines,
    }


def _validate_loopback_server_config(host: str, port: int, args: list[str]) -> None:
    """Enforce strict loopback bind host and block bind/port override flags in args."""
    if host not in ALLOWED_BIND_HOSTS:
        raise ValueError(f"LoopbackLlamaServer refused non-loopback bind host: {host!r}")
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        raise ValueError(f"LoopbackLlamaServer invalid port: {port!r}")
    for arg in args:
        if not isinstance(arg, str):
            raise ValueError(f"LoopbackLlamaServer argument must be str, got {type(arg).__name__}")
        if (
            arg in ("--host", "-H", "--port")
            or arg.startswith("--host=")
            or arg.startswith("-H=")
            or arg.startswith("--port=")
        ):
            raise ValueError(f"LoopbackLlamaServer refused bind/port override flag in args: {arg!r}")


class LoopbackLlamaServer:
    """Strict 127.0.0.1 llama-server.exe lifecycle guard with guaranteed teardown."""

    def __init__(
        self,
        llama_server_exe: Path,
        args: list[str],
        env: dict[str, str],
        port: int,
        startup_timeout_s: float = 180.0,
        host: str = LOOPBACK_HOST,
    ) -> None:
        args_copy = list(args)
        _validate_loopback_server_config(host, port, args_copy)
        self.llama_server_exe = llama_server_exe
        self.args = args_copy
        self.env = env
        self.host = host
        self.port = port
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[Any] | None = None
        self.log_file: Path | None = None
        self.log_handle: Any = None
        self.base_url = f"http://{self.host}:{self.port}"
        self.exit_code: int | None = None
        self.props: dict[str, Any] | None = None
        self.startup_error: str | None = None

    def start(self) -> bool:
        _validate_loopback_server_config(self.host, self.port, self.args)
        self.base_url = f"http://{self.host}:{self.port}"
        tmp = tempfile.NamedTemporaryFile(mode="w+", prefix="llama_srv_", suffix=".log", delete=False, encoding="utf-8")
        self.log_file = Path(tmp.name)
        self.log_handle = tmp
        cmd = [str(self.llama_server_exe), "--host", self.host, "--port", str(self.port)] + list(self.args)
        self.proc = subprocess.Popen(
            cmd,
            env=self.env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                self.exit_code = rc
                self.startup_error = f"llama-server exited prematurely with code {rc}"
                return False
            try:
                data = http_get_json(f"{self.base_url}/health", timeout_s=3.0)
                if isinstance(data, dict) and data.get("status") == "ok":
                    try:
                        self.props = http_get_json(f"{self.base_url}/props", timeout_s=5.0)
                    except (URLError, HTTPError, TimeoutError, ValueError, OSError) as exc:
                        LOGGER.debug("Unable to fetch /props after health check: %s", exc)
                        self.props = None
                    return True
            except (URLError, HTTPError, TimeoutError, ValueError, OSError):
                pass
            time.sleep(0.5)
        self.startup_error = f"llama-server did not become healthy within {self.startup_timeout_s:.0f}s"
        return False

    def read_log(self) -> str:
        if self.log_handle is not None:
            try:
                self.log_handle.flush()
            except (OSError, ValueError) as exc:
                LOGGER.debug("Server log flush skipped: %s", exc)
        if self.log_file is not None and self.log_file.exists():
            return self.log_file.read_text(encoding="utf-8", errors="replace")
        return ""

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=12.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10.0)
            self.exit_code = self.proc.returncode
            self.proc = None
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError as exc:
                LOGGER.debug("Server log close error: %s", exc)
            self.log_handle = None
        if self.log_file is not None:
            try:
                self.log_file.unlink(missing_ok=True)
            except OSError:
                pass
            self.log_file = None


def collect_environment(
    llama_bench_exe: Path,
    llama_server_exe: Path,
    env: dict[str, str],
    tool_eval_commit: str | None = None,
) -> dict[str, Any]:
    smi = query_nvidia_smi()
    cuda_info = verify_cuda_backend(llama_bench_exe, env)
    ver_info = detect_llama_version(llama_server_exe, env)
    ram_gib: float | None = None
    cpu_model = platform.processor() or "unknown"
    os_caption = platform.platform()
    if os.name == "nt":
        try:
            ps_cmd = (
                "$cs=Get-CimInstance Win32_ComputerSystem;"
                "$cpu=Get-CimInstance Win32_Processor | Select-Object -First 1;"
                "$os=Get-CimInstance Win32_OperatingSystem;"
                "@{model=$cs.Model;ram_gib=[math]::Round($cs.TotalPhysicalMemory/1GB,2);"
                "cpu=$cpu.Name;cores=$cpu.NumberOfCores;threads=$cpu.NumberOfLogicalProcessors;"
                "os_caption=$os.Caption;os_version=$os.Version;os_build=$os.BuildNumber} | ConvertTo-Json -Compress"
            )
            p = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=15)
            if p.returncode == 0 and p.stdout.strip():
                info = _loads_strict_json(p.stdout.strip())
                ram_gib = float(info.get("ram_gib"))
                cpu_model = str(info.get("cpu", cpu_model)).strip()
                os_caption = f"{info.get('os_caption', '')} {info.get('os_version', '')} (Build {info.get('os_build', '')})".strip()
                chassis_model = str(info.get("model", "")).strip()
            else:
                chassis_model = "unknown"
        except Exception:
            chassis_model = "unknown"
    else:
        chassis_model = "unknown"

    return {
        "schema_version": SCHEMA_VERSION,
        "captured_at_utc": utc_now_iso(),
        "hardware": {
            "system_model": sanitize_text(chassis_model),
            "gpu_name": sanitize_text(smi["gpu_name"]),
            "driver_version": sanitize_text(smi["driver_version"]),
            "vram_total_mib": smi["vram_total_mib"],
            "compute_capability": cuda_info["compute_capability"],
            "cpu_model": sanitize_text(cpu_model),
            "logical_cpus": os.cpu_count(),
            "ram_gib": ram_gib,
            "os": sanitize_text(os_caption),
            "python_version": platform.python_version(),
        },
        "runtime": {
            "llama_cpp_version_line": ver_info["version_line"],
            "llama_cpp_build": ver_info["build_number"],
            "llama_cpp_commit": ver_info["commit"],
            "cuda_device_verified": cuda_info["cuda_device_line"],
            "tool_eval_bench_commit": tool_eval_commit,
        },
        "benchmark_policy": {
            "bind_host": LOOPBACK_HOST,
            "single_resident_model": True,
            "idle_vram_threshold_mib": IDLE_VRAM_THRESHOLD_MIB,
            "zero_external_network": True,
        },
    }


def run_stage1_llama_bench(
    models: list[dict[str, Any]],
    llama_bench_exe: Path,
    env: dict[str, str],
    env_doc: dict[str, Any],
    deny_patterns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Stage 1: deterministic llama-bench pp512/tg128 baseline across all VRAM-fit models."""
    for entry in models:
        validate_model_entry(entry, deny_patterns=deny_patterns)
    rows: list[dict[str, Any]] = []
    for entry in models:
        model_id = entry["model_id"]
        model_path = Path(entry["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        weight_gib = round(model_path.stat().st_size / (1024 ** 3), 3)
        idle_before = wait_for_gpu_idle()
        cmd = [
            str(llama_bench_exe),
            "-m", str(model_path),
            "-p", "512",
            "-n", "128",
            "-r", "3",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--offline",
            "-o", "json",
        ]
        t0 = time.monotonic()
        with GpuMonitor() as mon:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        elapsed_s = round(time.monotonic() - t0, 3)
        idle_after = wait_for_gpu_idle()

        rec: dict[str, Any] = {
            "model_id": model_id,
            "model_path": f"<MODELS_DIR>/{model_path.name}",
            "weight_size_gib": weight_gib,
            "status": "error",
            "exit_code": proc.returncode,
            "wall_seconds": elapsed_s,
            "vram_idle_before_mib": idle_before["vram_used_mib"],
            "vram_peak_mib": mon.peak_vram_mib,
            "vram_idle_after_mib": idle_after["vram_used_mib"],
            "temp_idle_c": idle_before["temp_c"],
            "temp_peak_c": mon.peak_temp_c,
            "pp512": None,
            "tg128": None,
            "model_type": None,
            "n_params": None,
            "error": None,
        }
        if proc.returncode != 0:
            rec["error"] = sanitize_text((proc.stderr or proc.stdout or "").strip()[-800:])
        else:
            try:
                parsed = _loads_strict_json(proc.stdout)
                if not isinstance(parsed, list):
                    raise ValueError("Expected JSON list from llama-bench")
                for item in parsed:
                    if rec["model_type"] is None and item.get("model_type"):
                        rec["model_type"] = sanitize_text(str(item["model_type"]))
                    if rec["n_params"] is None and item.get("model_n_params") is not None:
                        rec["n_params"] = int(item["model_n_params"])
                    entry_stats = {
                        "avg_ts": round(float(item["avg_ts"]), 4),
                        "stddev_ts": round(float(item["stddev_ts"]), 4),
                        "samples_ts": [round(float(x), 4) for x in item.get("samples_ts", [])],
                        "n_prompt": int(item.get("n_prompt", 0)),
                        "n_gen": int(item.get("n_gen", 0)),
                    }
                    if int(item.get("n_prompt", 0)) == 512 and int(item.get("n_gen", 0)) == 0:
                        rec["pp512"] = entry_stats
                    elif int(item.get("n_prompt", 0)) == 0 and int(item.get("n_gen", 0)) == 128:
                        rec["tg128"] = entry_stats
                if rec["pp512"] is not None and rec["tg128"] is not None:
                    rec["status"] = "ok"
                else:
                    rec["error"] = "Missing pp512 or tg128 entry in llama-bench JSON output"
            except Exception as exc:
                rec["error"] = sanitize_text(f"Failed to parse llama-bench JSON: {exc}")
        rows.append(rec)
        print(
            f"[Stage 1] {model_id}: status={rec['status']} "
            f"pp512={rec['pp512']['avg_ts'] if rec['pp512'] else 'ERR'} "
            f"tg128={rec['tg128']['avg_ts'] if rec['tg128'] else 'ERR'} "
            f"peak_vram={rec['vram_peak_mib']:.0f}MiB",
            flush=True,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "stage1_llama_bench",
        "captured_at_utc": utc_now_iso(),
        "gpu_name": env_doc["hardware"]["gpu_name"],
        "driver_version": env_doc["hardware"]["driver_version"],
        "llama_cpp_build": env_doc["runtime"]["llama_cpp_build"],
        "llama_cpp_commit": env_doc["runtime"]["llama_cpp_commit"],
        "parameters": {
            "n_prompt": 512,
            "n_gen": 128,
            "repetitions": 3,
            "n_gpu_layers": 99,
            "flash_attn": "on",
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "offline": True,
        },
        "models": rows,
    }


def _extract_draft_metrics(timings: dict[str, Any], m_before: dict[str, float], m_after: dict[str, float]) -> tuple[int | None, int | None, float | None]:
    draft_n: int | None = None
    draft_acc: int | None = None
    if isinstance(timings.get("draft_n"), (int, float)) and not isinstance(timings.get("draft_n"), bool):
        draft_n = int(timings["draft_n"])
    if isinstance(timings.get("draft_n_accepted"), (int, float)) and not isinstance(timings.get("draft_n_accepted"), bool):
        draft_acc = int(timings["draft_n_accepted"])

    if draft_n is None:
        for key in ("llamacpp:n_tokens_drafted", "llamacpp:draft_tokens_total"):
            if key in m_after:
                draft_n = int(round(m_after[key] - m_before.get(key, 0.0)))
                break
    if draft_acc is None:
        for key in ("llamacpp:n_tokens_drafted_accepted", "llamacpp:draft_tokens_accepted_total"):
            if key in m_after:
                draft_acc = int(round(m_after[key] - m_before.get(key, 0.0)))
                break

    rate: float | None = None
    if draft_n is not None and draft_acc is not None and draft_n > 0:
        rate = round(draft_acc / draft_n, 6)
    return draft_n, draft_acc, rate


def _compute_causal_ratio(
    configs_by_id: dict[str, dict[str, Any]],
    baseline_id: str,
    candidate_id: str,
    label: str,
) -> dict[str, Any]:
    base = configs_by_id.get(baseline_id)
    cand = configs_by_id.get(candidate_id)
    if not base or not cand or base.get("status") != "ok" or cand.get("status") != "ok":
        return {
            "comparison_id": f"{candidate_id}_vs_{baseline_id}",
            "label": label,
            "baseline_config": baseline_id,
            "candidate_config": candidate_id,
            "status": "unavailable",
            "baseline_pooled_tg_tps": base["pooled_summary"]["pooled_predicted_per_second"] if base and base.get("pooled_summary") else None,
            "candidate_pooled_tg_tps": cand["pooled_summary"]["pooled_predicted_per_second"] if cand and cand.get("pooled_summary") else None,
            "speedup_ratio": None,
            "delta_pct": None,
            "note": (
                cand.get("error") if cand and cand.get("status") != "ok"
                else base.get("error") if base and base.get("status") != "ok"
                else "Missing config"
            ),
        }
    b_tps = float(base["pooled_summary"]["pooled_predicted_per_second"])
    c_tps = float(cand["pooled_summary"]["pooled_predicted_per_second"])
    ratio = round(c_tps / b_tps, 6) if b_tps > 0 else None
    delta_pct = round(((c_tps - b_tps) / b_tps) * 100.0, 3) if b_tps > 0 else None

    per_prompt_ratios: dict[str, float] = {}
    base_prompts = {p["prompt_id"]: p for p in base.get("prompts", []) if p.get("status") == "ok"}
    for cp in cand.get("prompts", []):
        pid = cp["prompt_id"]
        if cp.get("status") == "ok" and pid in base_prompts:
            bt = float(base_prompts[pid]["predicted_per_second"])
            ct = float(cp["predicted_per_second"])
            if bt > 0:
                per_prompt_ratios[pid] = round(ct / bt, 6)

    return {
        "comparison_id": f"{candidate_id}_vs_{baseline_id}",
        "label": label,
        "baseline_config": baseline_id,
        "candidate_config": candidate_id,
        "status": "ok",
        "baseline_pooled_tg_tps": b_tps,
        "candidate_pooled_tg_tps": c_tps,
        "speedup_ratio": ratio,
        "delta_pct": delta_pct,
        "per_prompt_speedup_ratios": per_prompt_ratios,
        "note": None,
    }


def run_stage2_causal_speculation(
    models_by_id: dict[str, dict[str, Any]],
    prompts: dict[str, dict[str, Any]],
    llama_server_exe: Path,
    env: dict[str, str],
    env_doc: dict[str, Any],
    max_tokens: int = 512,
    deny_patterns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Stage 2: matched causal MTP / DFlash / context sweep on loopback llama-server."""
    for required_id in ("Qwen3.8-27B-Q5_K_P", "Nemotron-3.5-Bolt-E4B-BF16"):
        if required_id not in models_by_id:
            raise ValueError(f"Stage 2 missing required allowlisted model: {required_id!r}")
        validate_model_entry(models_by_id[required_id], deny_patterns=deny_patterns)
    qwen_path = Path(models_by_id["Qwen3.8-27B-Q5_K_P"]["path"])
    nemo_path = Path(models_by_id["Nemotron-3.5-Bolt-E4B-BF16"]["path"])
    dflash_path = Path(models_by_id["Nemotron-3.5-Bolt-E4B-BF16"]["drafter_path"])

    plan = [
        {
            "config_id": "A_qwen38_27b_8k_mtp_off",
            "label": "Qwen3.8-27B Q5_K_P 8K MTP OFF",
            "model_id": "Qwen3.8-27B-Q5_K_P",
            "model_path": qwen_path,
            "drafter_path": None,
            "ctx_size": 8192,
            "requested_spec_type": "none",
            "requested_draft_max": 0,
            "extra_flags": ["--spec-type", "none"],
        },
        {
            "config_id": "B_qwen38_27b_8k_mtp_2",
            "label": "Qwen3.8-27B Q5_K_P 8K MTP-2",
            "model_id": "Qwen3.8-27B-Q5_K_P",
            "model_path": qwen_path,
            "drafter_path": None,
            "ctx_size": 8192,
            "requested_spec_type": "draft-mtp",
            "requested_draft_max": 2,
            "extra_flags": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
        },
        {
            "config_id": "C_qwen38_27b_8k_mtp_4",
            "label": "Qwen3.8-27B Q5_K_P 8K MTP-4",
            "model_id": "Qwen3.8-27B-Q5_K_P",
            "model_path": qwen_path,
            "drafter_path": None,
            "ctx_size": 8192,
            "requested_spec_type": "draft-mtp",
            "requested_draft_max": 4,
            "extra_flags": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        },
        {
            "config_id": "D_qwen38_27b_32k_mtp_off",
            "label": "Qwen3.8-27B Q5_K_P 32K MTP OFF",
            "model_id": "Qwen3.8-27B-Q5_K_P",
            "model_path": qwen_path,
            "drafter_path": None,
            "ctx_size": 32768,
            "requested_spec_type": "none",
            "requested_draft_max": 0,
            "extra_flags": ["--spec-type", "none"],
        },
        {
            "config_id": "E_qwen38_27b_32k_mtp_2",
            "label": "Qwen3.8-27B Q5_K_P 32K MTP-2",
            "model_id": "Qwen3.8-27B-Q5_K_P",
            "model_path": qwen_path,
            "drafter_path": None,
            "ctx_size": 32768,
            "requested_spec_type": "draft-mtp",
            "requested_draft_max": 2,
            "extra_flags": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
        },
        {
            "config_id": "F_nemotron_bolt_8k_dflash_off",
            "label": "Nemotron-3.5-Bolt-E4B BF16 8K DFlash OFF",
            "model_id": "Nemotron-3.5-Bolt-E4B-BF16",
            "model_path": nemo_path,
            "drafter_path": None,
            "ctx_size": 8192,
            "requested_spec_type": "none",
            "requested_draft_max": 0,
            "extra_flags": ["--spec-type", "none"],
        },
        {
            "config_id": "G_nemotron_bolt_8k_dflash_on",
            "label": "Nemotron-3.5-Bolt-E4B BF16 8K DFlash ON",
            "model_id": "Nemotron-3.5-Bolt-E4B-BF16",
            "model_path": nemo_path,
            "drafter_path": dflash_path,
            "ctx_size": 8192,
            "requested_spec_type": "draft-dflash",
            "requested_draft_max": 8,
            "extra_flags": [
                "--spec-type", "draft-dflash",
                "-md", str(dflash_path),
                "--spec-draft-ngl", "99",
                "--spec-draft-n-max", "8",
            ],
        },
    ]

    configs_out: list[dict[str, Any]] = []
    for cfg in plan:
        idle_before = wait_for_gpu_idle()
        port = find_free_loopback_port()
        raw_args = [
            "-m", str(cfg["model_path"]),
            "-a", cfg["model_id"],
            "-c", str(cfg["ctx_size"]),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-b", "512",
            "-ub", "128",
            "-np", "1",
            "--jinja",
            "--no-cache-prompt",
            "--metrics",
        ] + cfg["extra_flags"]

        sanitized_flags = [
            f"<MODELS_DIR>/{cfg['model_path'].name}" if a == str(cfg["model_path"])
            else (f"<MODELS_DIR>/{cfg['drafter_path'].name}" if cfg["drafter_path"] and a == str(cfg["drafter_path"]) else a)
            for a in raw_args
        ]

        srv = LoopbackLlamaServer(llama_server_exe, raw_args, env, port=port)
        cfg_rec: dict[str, Any] = {
            "config_id": cfg["config_id"],
            "label": cfg["label"],
            "model_id": cfg["model_id"],
            "model_path": f"<MODELS_DIR>/{cfg['model_path'].name}",
            "drafter_path": f"<MODELS_DIR>/{cfg['drafter_path'].name}" if cfg["drafter_path"] else None,
            "ctx_size": cfg["ctx_size"],
            "requested_spec_type": cfg["requested_spec_type"],
            "requested_draft_max": cfg["requested_draft_max"],
            "cli_flags": sanitized_flags,
            "status": "error",
            "server_exit_code": None,
            "effective_settings": None,
            "vram_idle_before_mib": idle_before["vram_used_mib"],
            "vram_loaded_mib": None,
            "vram_peak_mib": None,
            "vram_idle_after_mib": None,
            "temp_idle_c": idle_before["temp_c"],
            "temp_peak_c": None,
            "prompts": [],
            "pooled_summary": None,
            "error": None,
        }

        try:
            with GpuMonitor() as mon:
                healthy = srv.start()
                startup_log = srv.read_log()
                cfg_rec["effective_settings"] = parse_server_startup_log(startup_log, srv.props)
                if not healthy:
                    cfg_rec["server_exit_code"] = srv.exit_code
                    tail_lines = [ln.strip() for ln in startup_log.splitlines() if ln.strip()][-15:]
                    cfg_rec["error"] = sanitize_text(
                        f"{srv.startup_error}. Tail: " + " | ".join(tail_lines)
                    )
                else:
                    loaded_smi = query_nvidia_smi()
                    cfg_rec["vram_loaded_mib"] = loaded_smi["vram_used_mib"]

                    # Short unmeasured warmup turn to settle CUDA graphs / kernels.
                    try:
                        http_post_json(
                            f"{srv.base_url}/v1/chat/completions",
                            {
                                "model": cfg["model_id"],
                                "messages": [{"role": "user", "content": "Reply with OK."}],
                                "temperature": 0.0,
                                "seed": 42,
                                "max_tokens": 8,
                                "cache_prompt": False,
                            },
                            timeout_s=120.0,
                        )
                    except (URLError, HTTPError, TimeoutError, ValueError, OSError) as exc:
                        LOGGER.warning("Warmup request did not complete cleanly: %s", exc)

                    prompt_runs: list[dict[str, Any]] = []
                    all_ok = True
                    for pid in ("prompt_1_prose", "prompt_2_structured", "prompt_3_coding"):
                        pinfo = prompts[pid]
                        m_before: dict[str, float] = {}
                        try:
                            m_before = parse_prometheus_metrics(http_get_text(f"{srv.base_url}/metrics", timeout_s=5.0))
                        except (URLError, HTTPError, TimeoutError, OSError) as exc:
                            LOGGER.debug("Pre-prompt /metrics fetch failed: %s", exc)
                        payload = {
                            "model": cfg["model_id"],
                            "messages": [{"role": "user", "content": pinfo["text"]}],
                            "temperature": 0.0,
                            "seed": 42,
                            "max_tokens": max_tokens,
                            "cache_prompt": False,
                        }
                        t0 = time.monotonic()
                        try:
                            resp = http_post_json(f"{srv.base_url}/v1/chat/completions", payload, timeout_s=300.0)
                            wall_ms = round((time.monotonic() - t0) * 1000.0, 3)
                            m_after: dict[str, float] = {}
                            try:
                                m_after = parse_prometheus_metrics(http_get_text(f"{srv.base_url}/metrics", timeout_s=5.0))
                            except (URLError, HTTPError, TimeoutError, OSError) as exc:
                                LOGGER.debug("Post-prompt /metrics fetch failed: %s", exc)
                            timings = resp.get("timings") or {}
                            usage = resp.get("usage") or {}
                            choices = resp.get("choices") or [{}]
                            msg = choices[0].get("message") or {}
                            finish_reason = choices[0].get("finish_reason")
                            prompt_n = int(timings.get("prompt_n", usage.get("prompt_tokens", 0)))
                            predicted_n = int(timings.get("predicted_n", usage.get("completion_tokens", 0)))
                            prompt_ms = round(float(timings.get("prompt_ms", 0.0)), 3)
                            predicted_ms = round(float(timings.get("predicted_ms", 0.0)), 3)
                            pp_tps = round(float(timings.get("prompt_per_second", (prompt_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0)), 4)
                            tg_tps = round(float(timings.get("predicted_per_second", (predicted_n / (predicted_ms / 1000.0)) if predicted_ms > 0 else 0.0)), 4)
                            draft_n, draft_acc, draft_rate = _extract_draft_metrics(timings, m_before, m_after)
                            prompt_runs.append({
                                "prompt_id": pid,
                                "prompt_sha256": pinfo["sha256"],
                                "status": "ok",
                                "finish_reason": finish_reason,
                                "prompt_n": prompt_n,
                                "predicted_n": predicted_n,
                                "prompt_ms": prompt_ms,
                                "predicted_ms": predicted_ms,
                                "prompt_per_second": pp_tps,
                                "predicted_per_second": tg_tps,
                                "wall_ms": wall_ms,
                                "draft_n": draft_n,
                                "draft_n_accepted": draft_acc,
                                "draft_acceptance_rate": draft_rate,
                                "content_chars": len(msg.get("content") or ""),
                                "reasoning_chars": len(msg.get("reasoning_content") or ""),
                                "error": None,
                            })
                        except Exception as exc:
                            wall_ms = round((time.monotonic() - t0) * 1000.0, 3)
                            all_ok = False
                            prompt_runs.append({
                                "prompt_id": pid,
                                "prompt_sha256": pinfo["sha256"],
                                "status": "error",
                                "finish_reason": None,
                                "prompt_n": 0,
                                "predicted_n": 0,
                                "prompt_ms": 0.0,
                                "predicted_ms": 0.0,
                                "prompt_per_second": 0.0,
                                "predicted_per_second": 0.0,
                                "wall_ms": wall_ms,
                                "draft_n": None,
                                "draft_n_accepted": None,
                                "draft_acceptance_rate": None,
                                "content_chars": 0,
                                "reasoning_chars": 0,
                                "error": sanitize_text(str(exc)),
                            })

                    cfg_rec["prompts"] = prompt_runs
                    # Re-read log after inference in case draft stats or runtime warnings appeared.
                    cfg_rec["effective_settings"] = parse_server_startup_log(srv.read_log(), srv.props)
                    if all_ok and prompt_runs:
                        tot_pn = sum(p["prompt_n"] for p in prompt_runs)
                        tot_gn = sum(p["predicted_n"] for p in prompt_runs)
                        tot_pms = round(sum(p["prompt_ms"] for p in prompt_runs), 3)
                        tot_gms = round(sum(p["predicted_ms"] for p in prompt_runs), 3)
                        pooled_pp = round(tot_pn / (tot_pms / 1000.0), 4) if tot_pms > 0 else 0.0
                        pooled_tg = round(tot_gn / (tot_gms / 1000.0), 4) if tot_gms > 0 else 0.0
                        d_ns = [p["draft_n"] for p in prompt_runs if p["draft_n"] is not None]
                        d_accs = [p["draft_n_accepted"] for p in prompt_runs if p["draft_n_accepted"] is not None]
                        tot_dn = sum(d_ns) if len(d_ns) == len(prompt_runs) else None
                        tot_da = sum(d_accs) if len(d_accs) == len(prompt_runs) else None
                        pooled_dr = round(tot_da / tot_dn, 6) if (tot_dn is not None and tot_da is not None and tot_dn > 0) else None
                        cfg_rec["pooled_summary"] = {
                            "total_prompt_n": tot_pn,
                            "total_predicted_n": tot_gn,
                            "total_prompt_ms": tot_pms,
                            "total_predicted_ms": tot_gms,
                            "pooled_prompt_per_second": pooled_pp,
                            "pooled_predicted_per_second": pooled_tg,
                            "total_draft_n": tot_dn,
                            "total_draft_n_accepted": tot_da,
                            "pooled_draft_acceptance_rate": pooled_dr,
                        }
                        cfg_rec["status"] = "ok"
                    else:
                        cfg_rec["error"] = "One or more prompts failed during execution"
            cfg_rec["vram_peak_mib"] = mon.peak_vram_mib
            cfg_rec["temp_peak_c"] = mon.peak_temp_c
        finally:
            srv.stop()
            idle_after = wait_for_gpu_idle()
            cfg_rec["vram_idle_after_mib"] = idle_after["vram_used_mib"]
            if cfg_rec["server_exit_code"] is None:
                cfg_rec["server_exit_code"] = srv.exit_code

        configs_out.append(cfg_rec)
        ps = cfg_rec["pooled_summary"]
        print(
            f"[Stage 2] {cfg['config_id']}: status={cfg_rec['status']} "
            f"pooled_tg={ps['pooled_predicted_per_second'] if ps else 'ERR'} "
            f"draft_rate={ps['pooled_draft_acceptance_rate'] if ps else 'N/A'} "
            f"peak_vram={cfg_rec['vram_peak_mib']}MiB",
            flush=True,
        )

    by_id = {c["config_id"]: c for c in configs_out}
    comparisons = [
        _compute_causal_ratio(by_id, "A_qwen38_27b_8k_mtp_off", "B_qwen38_27b_8k_mtp_2", "Qwen3.8-27B 8K: MTP-2 vs MTP OFF"),
        _compute_causal_ratio(by_id, "A_qwen38_27b_8k_mtp_off", "C_qwen38_27b_8k_mtp_4", "Qwen3.8-27B 8K: MTP-4 vs MTP OFF"),
        _compute_causal_ratio(by_id, "D_qwen38_27b_32k_mtp_off", "E_qwen38_27b_32k_mtp_2", "Qwen3.8-27B 32K: MTP-2 vs MTP OFF"),
        _compute_causal_ratio(by_id, "A_qwen38_27b_8k_mtp_off", "D_qwen38_27b_32k_mtp_off", "Qwen3.8-27B MTP OFF: 32K vs 8K"),
        _compute_causal_ratio(by_id, "B_qwen38_27b_8k_mtp_2", "E_qwen38_27b_32k_mtp_2", "Qwen3.8-27B MTP-2: 32K vs 8K"),
        _compute_causal_ratio(by_id, "F_nemotron_bolt_8k_dflash_off", "G_nemotron_bolt_8k_dflash_on", "Nemotron-3.5-Bolt-E4B 8K: DFlash ON vs OFF"),
    ]

    prompts_manifest = {
        pid: {"title": info["title"], "char_len": info["char_len"], "sha256": info["sha256"]}
        for pid, info in prompts.items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "stage2_causal_speculation",
        "captured_at_utc": utc_now_iso(),
        "gpu_name": env_doc["hardware"]["gpu_name"],
        "driver_version": env_doc["hardware"]["driver_version"],
        "llama_cpp_build": env_doc["runtime"]["llama_cpp_build"],
        "llama_cpp_commit": env_doc["runtime"]["llama_cpp_commit"],
        "sampling": {
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "cache_prompt": False,
        },
        "prompts_manifest": prompts_manifest,
        "configs": configs_out,
        "causal_comparisons": comparisons,
    }


def _extract_tool_eval_summary(raw: dict[str, Any], server_metrics: dict[str, float] | None = None) -> dict[str, Any]:
    """Normalize tool-eval-bench --json-file output into a clean, path-free ASCII schema."""
    scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
    summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
    results_list = (
        scores.get("scenario_results")
        or raw.get("scenario_results")
        or raw.get("results")
        or raw.get("scenarios")
        or []
    )
    if not isinstance(results_list, list):
        results_list = []

    scenario_items: list[dict[str, Any]] = []
    failure_breakdown: dict[str, int] = {}
    passed_count = 0
    partial_count = 0
    failed_count = 0
    total_points = 0
    tps_values: list[float] = []

    for item in results_list:
        if not isinstance(item, dict):
            continue
        raw_status = str(item.get("status") or "").lower().strip()
        if raw_status == "pass":
            passed = True
            status_norm = "pass"
            passed_count += 1
        elif raw_status == "partial":
            passed = False
            status_norm = "partial"
            partial_count += 1
        elif raw_status in ("fail", "failed", "error", "timeout"):
            passed = False
            status_norm = "fail"
            failed_count += 1
        else:
            passed = bool(item.get("passed", item.get("success", False)))
            status_norm = "pass" if passed else "fail"
            if passed:
                passed_count += 1
            else:
                failed_count += 1

        pts_raw = item.get("points")
        if isinstance(pts_raw, int) and not isinstance(pts_raw, bool):
            pts = pts_raw
        else:
            pts = 2 if status_norm == "pass" else (1 if status_norm == "partial" else 0)
        total_points += pts

        if status_norm != "pass":
            cat = sanitize_text(str(item.get("category") or "unknown"))
            sid = sanitize_text(str(item.get("scenario_id") or item.get("id") or "unknown"))
            reason = f"{status_norm}:cat_{cat}:{sid}"
            failure_breakdown[reason] = failure_breakdown.get(reason, 0) + 1

        for tps_key in ("tokens_per_second", "gen_tps", "avg_tps", "decode_tps", "tps"):
            val = item.get(tps_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
                tps_values.append(float(val))
                break

        note_parts: list[str] = []
        for err_key in ("error", "failure_reason", "notes", "reason", "detail", "details"):
            val = item.get(err_key)
            if isinstance(val, str) and val.strip():
                note_parts.append(val.strip())
            elif isinstance(val, list) and val:
                note_parts.append("; ".join(str(x) for x in val[:3]))
        err_text = sanitize_text(" | ".join(note_parts))[:240] or None

        dur_val = item.get("duration_seconds")
        dur_s = round(float(dur_val), 3) if isinstance(dur_val, (int, float)) and not isinstance(dur_val, bool) and math.isfinite(dur_val) else None

        scenario_items.append({
            "id": sanitize_text(str(item.get("scenario_id") or item.get("id") or "")),
            "name": sanitize_text(str(item.get("name") or item.get("scenario_name") or "")),
            "category": sanitize_text(str(item.get("category") or "unknown")),
            "status": status_norm,
            "passed": passed,
            "points": pts,
            "score": round(pts / 2.0, 4),
            "duration_seconds": dur_s,
            "turns": int(item["turns"]) if isinstance(item.get("turns"), int) and not isinstance(item.get("turns"), bool) else None,
            "error": err_text,
        })

    total = len(scenario_items)
    max_points_raw = scores.get("max_points")
    max_points = int(max_points_raw) if isinstance(max_points_raw, int) and not isinstance(max_points_raw, bool) else (total * 2)
    total_points_raw = scores.get("total_points")
    if isinstance(total_points_raw, int) and not isinstance(total_points_raw, bool) and total_points_raw == total_points:
        total_points = total_points_raw

    pass_rate = round(passed_count / total, 6) if total > 0 else 0.0
    points_rate = round(total_points / max_points, 6) if max_points > 0 else 0.0

    def _pick_float(*sources: Any) -> float | None:
        for val in sources:
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return round(float(val), 4)
        return None

    overall_score = _pick_float(
        raw.get("final_score"),
        scores.get("final_score"),
        summary.get("overall_score"),
        round(points_rate * 100.0, 4) if max_points > 0 else None,
    )
    weighted_score = _pick_float(raw.get("weighted_score"), scores.get("weighted_score"))
    deployability = _pick_float(raw.get("deployability"), scores.get("deployability"))
    responsiveness = _pick_float(raw.get("responsiveness"), scores.get("responsiveness"))

    server_avg_tps: float | None = None
    if server_metrics:
        tok_pred = server_metrics.get("llamacpp:tokens_predicted_total")
        sec_pred = server_metrics.get("llamacpp:tokens_predicted_seconds_total")
        if tok_pred is not None and sec_pred is not None and sec_pred > 0:
            server_avg_tps = round(tok_pred / sec_pred, 4)
        elif server_metrics.get("llamacpp:predicted_tokens_seconds") is not None and server_metrics["llamacpp:predicted_tokens_seconds"] > 0:
            server_avg_tps = round(server_metrics["llamacpp:predicted_tokens_seconds"], 4)

    avg_tps = _pick_float(
        server_avg_tps,
        scores.get("avg_tokens_per_second"),
        scores.get("avg_tps"),
        summary.get("avg_tokens_per_second"),
        (sum(tps_values) / len(tps_values)) if tps_values else None,
    )

    rating_raw = str(raw.get("rating") or scores.get("rating") or "")
    rating_ascii = sanitize_text("".join(ch for ch in rating_raw if ord(ch) < 128)).strip() or None

    return {
        "scenarios_total": total,
        "scenarios_passed": passed_count,
        "scenarios_partial": partial_count,
        "scenarios_failed": failed_count,
        "total_points": total_points,
        "max_points": max_points,
        "pass_rate": pass_rate,
        "points_rate": points_rate,
        "overall_score": overall_score,
        "weighted_score": weighted_score,
        "deployability": deployability,
        "responsiveness": responsiveness,
        "rating_label": rating_ascii,
        "tool_accuracy": points_rate,
        "avg_decode_tps": avg_tps,
        "failure_breakdown": dict(sorted(failure_breakdown.items())),
        "scenario_results": scenario_items,
    }


def run_stage3_tool_eval(
    models: list[dict[str, Any]],
    llama_server_exe: Path,
    tool_eval_exe: Path,
    env: dict[str, str],
    env_doc: dict[str, Any],
    ctx_size: int = 16384,
    timeout_s: int = 180,
    deny_patterns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Stage 3: live tool-eval-bench --short reliability sweep across 4 key models."""
    for entry in models:
        validate_model_entry(entry, deny_patterns=deny_patterns)
    rows: list[dict[str, Any]] = []
    for entry in models:
        model_id = entry["model_id"]
        model_path = Path(entry["path"])
        idle_before = wait_for_gpu_idle()
        port = find_free_loopback_port()
        srv_args = [
            "-m", str(model_path),
            "-a", model_id,
            "-c", str(ctx_size),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-np", "1",
            "--jinja",
            "--metrics",
        ]
        srv = LoopbackLlamaServer(llama_server_exe, srv_args, env, port=port)
        rec: dict[str, Any] = {
            "model_id": model_id,
            "model_path": f"<MODELS_DIR>/{model_path.name}",
            "status": "error",
            "exit_code": None,
            "server_ctx_size": ctx_size,
            "effective_settings": None,
            "vram_idle_before_mib": idle_before["vram_used_mib"],
            "vram_loaded_mib": None,
            "vram_peak_mib": None,
            "vram_idle_after_mib": None,
            "temp_idle_c": idle_before["temp_c"],
            "temp_peak_c": None,
            "total_wall_seconds": None,
            "scenarios_total": 0,
            "scenarios_passed": 0,
            "scenarios_partial": 0,
            "scenarios_failed": 0,
            "total_points": 0,
            "max_points": 0,
            "pass_rate": 0.0,
            "points_rate": 0.0,
            "overall_score": None,
            "weighted_score": None,
            "deployability": None,
            "responsiveness": None,
            "rating_label": None,
            "tool_accuracy": None,
            "avg_decode_tps": None,
            "failure_breakdown": {},
            "scenario_results": [],
            "error": None,
        }
        try:
            with GpuMonitor() as mon:
                healthy = srv.start()
                rec["effective_settings"] = parse_server_startup_log(srv.read_log(), srv.props)
                if not healthy:
                    rec["error"] = sanitize_text(srv.startup_error or "llama-server failed to start")
                else:
                    rec["vram_loaded_mib"] = query_nvidia_smi()["vram_used_mib"]
                    with tempfile.TemporaryDirectory(prefix="teb_run_") as tmpdir:
                        tmp_dir_path = Path(tmpdir)
                        json_out = tmp_dir_path / "tool_eval_result.json"
                        runs_dir = tmp_dir_path / "runs"
                        teb_cmd = [
                            str(tool_eval_exe),
                            "run",
                            "--base-url", f"{srv.base_url}/v1",
                            "--model", model_id,
                            "--backend", "llamacpp",
                            "--format", "openai",
                            "--parallel", "1",
                            "--seed", "42",
                            "--short",
                            "--timeout", str(timeout_s),
                            "--json-file", str(json_out),
                            "--no-live",
                            "--redact-url",
                            "--output-dir", str(runs_dir),
                        ]
                        t0 = time.monotonic()
                        proc = subprocess.run(
                            teb_cmd,
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=2400,
                        )
                        rec["total_wall_seconds"] = round(time.monotonic() - t0, 3)
                        rec["exit_code"] = proc.returncode
                        srv_metrics: dict[str, float] = {}
                        try:
                            srv_metrics = parse_prometheus_metrics(http_get_text(f"{srv.base_url}/metrics", timeout_s=5.0))
                        except (URLError, HTTPError, TimeoutError, OSError) as exc:
                            LOGGER.debug("Post-Stage3 /metrics fetch failed: %s", exc)
                        if json_out.exists():
                            raw_teb = _loads_strict_json(json_out.read_text(encoding="utf-8"))
                            norm = _extract_tool_eval_summary(raw_teb, server_metrics=srv_metrics)
                            rec.update(norm)
                            if rec["scenarios_total"] > 0:
                                rec["status"] = "ok"
                            else:
                                rec["error"] = sanitize_text(
                                    f"tool-eval-bench produced 0 scenarios (rc={proc.returncode}). "
                                    + (proc.stderr or proc.stdout or "")[-400:]
                                )
                        else:
                            rec["error"] = sanitize_text(
                                f"tool-eval-bench did not write JSON output (rc={proc.returncode}). "
                                + (proc.stderr or proc.stdout or "")[-600:]
                            )
            rec["vram_peak_mib"] = mon.peak_vram_mib
            rec["temp_peak_c"] = mon.peak_temp_c
        finally:
            srv.stop()
            idle_after = wait_for_gpu_idle()
            rec["vram_idle_after_mib"] = idle_after["vram_used_mib"]

        rows.append(rec)
        print(
            f"[Stage 3] {model_id}: status={rec['status']} "
            f"passed={rec['scenarios_passed']}/{rec['scenarios_total']} "
            f"pass_rate={rec['pass_rate']:.3f} score={rec['overall_score']} "
            f"tps={rec['avg_decode_tps']} wall={rec['total_wall_seconds']}s",
            flush=True,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "stage3_tool_eval_short",
        "captured_at_utc": utc_now_iso(),
        "gpu_name": env_doc["hardware"]["gpu_name"],
        "driver_version": env_doc["hardware"]["driver_version"],
        "llama_cpp_build": env_doc["runtime"]["llama_cpp_build"],
        "llama_cpp_commit": env_doc["runtime"]["llama_cpp_commit"],
        "tool_eval_bench_commit": env_doc["runtime"]["tool_eval_bench_commit"],
        "suite": "short",
        "seed": 42,
        "server_ctx_size": ctx_size,
        "models": rows,
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run controlled RTX 5090 local LLM benchmark stages.")
    p.add_argument("--bin-dir", required=True, help="Directory containing llama-bench.exe and llama-server.exe")
    p.add_argument("--cuda-dll-dir", default=None, help="Optional directory containing CUDA runtime DLLs (e.g. cudart64_13.dll)")
    p.add_argument("--models-manifest", required=True, help="JSON file mapping model_id -> local GGUF paths")
    p.add_argument("--prompts-file", required=True, help="Path to sanitized TEST-PROMPTS.md")
    p.add_argument("--tool-eval-exe", default=None, help="Path to tool-eval-bench executable (required for stage3/all)")
    p.add_argument("--tool-eval-commit", default=None, help="Pinned git commit SHA of tool-eval-bench")
    p.add_argument("--out-dir", required=True, help="Output directory for results/*.json")
    p.add_argument("--stage", choices=("all", "env", "stage1", "stage2", "stage3"), default="all")
    p.add_argument("--stage2-max-tokens", type=int, default=512)
    p.add_argument("--stage3-ctx", type=int, default=16384)
    p.add_argument(
        "--deny-pattern",
        action="append",
        default=[],
        help="Optional case-insensitive substring refused in model IDs or paths (repeatable)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    bin_dir = Path(args.bin_dir).resolve()
    cuda_dll_dir = Path(args.cuda_dll_dir).resolve() if args.cuda_dll_dir else None
    manifest_path = Path(args.models_manifest).resolve()
    prompts_path = Path(args.prompts_file).resolve()
    out_dir = Path(args.out_dir).resolve()
    deny_patterns = tuple(args.deny_pattern or ())

    llama_bench_exe = bin_dir / ("llama-bench.exe" if os.name == "nt" else "llama-bench")
    llama_server_exe = bin_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if not llama_bench_exe.exists() or not llama_server_exe.exists():
        raise FileNotFoundError(f"Expected llama-bench and llama-server inside {bin_dir}")

    manifest = _loads_strict_json(manifest_path.read_text(encoding="utf-8"))
    validate_models_manifest(manifest, deny_patterns=deny_patterns)
    stage1_models = manifest["stage1_models"]
    stage3_models = manifest["stage3_models"]
    models_by_id = {m["model_id"]: m for m in stage1_models}

    env = build_exec_env(bin_dir, cuda_dll_dir)
    env_doc = collect_environment(llama_bench_exe, llama_server_exe, env, tool_eval_commit=args.tool_eval_commit)
    write_json_atomic(out_dir / "environment.json", env_doc)

    if args.stage in ("all", "stage1"):
        s1 = run_stage1_llama_bench(stage1_models, llama_bench_exe, env, env_doc, deny_patterns=deny_patterns)
        write_json_atomic(out_dir / "stage1_llama_bench.json", s1)

    if args.stage in ("all", "stage2"):
        prompts = load_prompts_from_markdown(prompts_path)
        s2 = run_stage2_causal_speculation(
            models_by_id,
            prompts,
            llama_server_exe,
            env,
            env_doc,
            max_tokens=args.stage2_max_tokens,
            deny_patterns=deny_patterns,
        )
        write_json_atomic(out_dir / "stage2_causal_speculation.json", s2)

    if args.stage in ("all", "stage3"):
        if not args.tool_eval_exe:
            raise ValueError("--tool-eval-exe is required for stage3")
        s3 = run_stage3_tool_eval(
            stage3_models,
            llama_server_exe,
            Path(args.tool_eval_exe).resolve(),
            env,
            env_doc,
            ctx_size=args.stage3_ctx,
            deny_patterns=deny_patterns,
        )
        write_json_atomic(out_dir / "stage3_tool_eval_short.json", s3)

    return 0


if __name__ == "__main__":
    sys.exit(main())
