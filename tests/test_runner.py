"""Unit tests for runner.py loopback, URL scheme, model allowlist, and b13121 log-parser guards."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rtx5090_benchmarks.runner import (  # noqa: E402
    LoopbackLlamaServer,
    PUBLIC_SAFE_MODEL_ALLOWLIST,
    _loads_strict_json,
    http_get_json,
    http_get_text,
    http_post_json,
    parse_server_startup_log,
    run_stage1_llama_bench,
    run_stage2_causal_speculation,
    run_stage3_tool_eval,
    validate_loopback_url,
    validate_model_entry,
    validate_models_manifest,
)


class TestRunnerSafetyGuards(unittest.TestCase):
    def test_loopback_server_rejects_host_and_port_override_flags(self) -> None:
        bad_arg_sets = (
            ["--host", "0.0.0.0", "-c", "8192"],
            ["--host=0.0.0.0", "-c", "8192"],
            ["-H", "0.0.0.0"],
            ["-H=0.0.0.0"],
            ["--port", "9999"],
            ["--port=9999"],
        )
        for bad_args in bad_arg_sets:
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_args}"):
                LoopbackLlamaServer(Path("llama-server"), bad_args, {}, port=8080)

        with self.assertRaises(ValueError):
            LoopbackLlamaServer(Path("llama-server"), ["-c", "8192"], {}, port=8080, host="0.0.0.0")

        # Mutating host or args after __init__ must also fail closed inside start()
        srv = LoopbackLlamaServer(Path("llama-server"), ["-c", "8192"], {}, port=8080)
        srv.args.extend(["--host", "0.0.0.0"])
        with self.assertRaises(ValueError):
            srv.start()

        srv2 = LoopbackLlamaServer(Path("llama-server"), ["-c", "8192"], {}, port=8080, host="localhost")
        self.assertEqual(srv2.base_url, "http://localhost:8080")
        srv2.host = "0.0.0.0"
        with self.assertRaises(ValueError):
            srv2.start()

    def test_http_helpers_refuse_file_ftp_and_non_loopback_urls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="runner_url_guard_") as tmp:
            secret = Path(tmp) / "secret.json"
            secret.write_text('{"leaked": true}', encoding="utf-8")
            file_url = secret.as_uri()

            for bad_url in (
                file_url,
                "ftp://127.0.0.1/data.json",
                "http://0.0.0.0:8080/health",
                "http://example.com/v1/chat/completions",
                "https://169.254.169.254/latest/meta-data/",
                "",
            ):
                with self.assertRaises(ValueError, msg=f"http_get_json failed to reject {bad_url}"):
                    http_get_json(bad_url)
                with self.assertRaises(ValueError, msg=f"http_get_text failed to reject {bad_url}"):
                    http_get_text(bad_url)
                with self.assertRaises(ValueError, msg=f"http_post_json failed to reject {bad_url}"):
                    http_post_json(bad_url, {"ping": 1})

        for ok_url in (
            "http://127.0.0.1:8080/health",
            "http://localhost:8080/props",
            "https://[::1]:8443/metrics",
        ):
            self.assertEqual(validate_loopback_url(ok_url), ok_url)

    def test_model_allowlist_and_forbidden_substrings_guard(self) -> None:
        valid_stage1 = [
            {
                "model_id": "Qwen3.8-27B-Q5_K_P",
                "path": "/models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
            },
            {
                "model_id": "Nemotron-3.5-Bolt-E4B-BF16",
                "path": "/models/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf",
                "drafter_path": "/models/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf",
            },
        ]
        validate_models_manifest({"stage1_models": valid_stage1, "stage3_models": valid_stage1})
        self.assertEqual(len(PUBLIC_SAFE_MODEL_ALLOWLIST), 6)

        # Unlisted model ID rejected
        with self.assertRaises(ValueError):
            validate_model_entry({"model_id": "Unlisted-4B-Model", "path": "/models/unlisted-4b.gguf"})

        # Unlisted filename under valid model ID rejected
        with self.assertRaises(ValueError):
            validate_model_entry({"model_id": "Qwen3.8-27B-Q5_K_P", "path": "/models/unexpected.gguf"})

        # Unlisted drafter filename rejected
        with self.assertRaises(ValueError):
            validate_model_entry({
                "model_id": "Nemotron-3.5-Bolt-E4B-BF16",
                "path": "/models/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf",
                "drafter_path": "/models/unlisted-drafter.gguf",
            })

        # Forbidden substring rejected even if path ends with valid filename
        with self.assertRaises(ValueError):
            validate_model_entry({
                "model_id": "Qwen3.8-27B-Q5_K_P",
                "path": "/restricted_vault/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
            })

        # Custom --deny-pattern rejected
        with self.assertRaises(ValueError):
            validate_model_entry(
                valid_stage1[0],
                deny_patterns=("qwen3.8-27b",),
            )

        # Stage entrypoints fail fast BEFORE touching GPU / nvidia-smi
        bad_entry = [{"model_id": "Unlisted-Private-4B", "path": "/models/private-4b.gguf"}]
        with self.assertRaises(ValueError):
            run_stage1_llama_bench(bad_entry, Path("llama-bench"), {}, {})
        with self.assertRaises(ValueError):
            run_stage2_causal_speculation({"Unlisted-Private-4B": bad_entry[0]}, {}, Path("llama-server"), {}, {})
        with self.assertRaises(ValueError):
            run_stage3_tool_eval(bad_entry, Path("llama-server"), Path("tool-eval-bench"), {}, {})

    def test_b13121_startup_log_parser_extracts_effective_fields(self) -> None:
        sample_b13121_log = "\n".join([
            "0.01.100.001 I load_tensors: offloaded 65/65 layers to GPU",
            "0.02.200.002 I init: n_ctx           = 8192",
            "0.02.200.003 I init: n_batch         = 512",
            "0.02.200.004 I init: n_ubatch        = 128",
            "0.02.200.005 I init: flash_attn      = on",
            "0.07.372.763 I common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash'",
            "0.11.107.588 I slot print_timing: id 0 | task 6 | draft acceptance = 0.41402 (378 accepted / 913 generated)",
        ])
        parsed = parse_server_startup_log(sample_b13121_log, None)
        self.assertEqual(parsed["n_ctx"], 8192)
        self.assertEqual(parsed["n_batch"], 512)
        self.assertEqual(parsed["n_ubatch"], 128)
        self.assertEqual(parsed["flash_attn"], "on")
        self.assertEqual(parsed["offloaded_layers"], 65)
        self.assertEqual(parsed["total_layers"], 65)
        self.assertTrue(parsed["speculative_active_from_log"])
        self.assertFalse(parsed["fallback_detected"])

        # Re-verify parser against all committed Stage 2 spec_log_highlights verbatim
        s2 = json.loads((REPO_ROOT / "results" / "stage2_causal_speculation.json").read_text(encoding="utf-8"))
        for cfg in s2["configs"]:
            es = cfg["effective_settings"]
            recomputed = parse_server_startup_log("\n".join(es["spec_log_highlights"]), {"n_ctx": es["n_ctx"]})
            expected_active = cfg["requested_spec_type"] != "none"
            self.assertEqual(
                recomputed["speculative_active_from_log"],
                expected_active,
                f"Mismatch on {cfg['config_id']}",
            )
            self.assertEqual(es["speculative_active_from_log"], expected_active)

    def test_runner_strict_json_rejects_duplicates_and_nan(self) -> None:
        with self.assertRaises(ValueError):
            _loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            _loads_strict_json('{"a": NaN}')
        self.assertEqual(_loads_strict_json('{"a": 1}'), {"a": 1})


if __name__ == "__main__":
    unittest.main()
