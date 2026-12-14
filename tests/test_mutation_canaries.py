"""Planted-defect mutation canaries proving the verifier catches forged or leaky receipts.

Each canary copies the verified results directory into an isolated temp workspace,
mutates exactly one invariant, and asserts that verify_results_directory goes RED
with the exact expected error code.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rtx5090_benchmarks.verifier import verify_results_directory  # noqa: E402


class TestMutationCanaries(unittest.TestCase):
    def _clone_workspace(self) -> tuple[tempfile.TemporaryDirectory[str], Path, Path, Path]:
        tmp = tempfile.TemporaryDirectory(prefix="canary_")
        root = Path(tmp.name)
        res_dst = root / "results"
        shutil.copytree(REPO_ROOT / "results", res_dst)
        prompts_dst = root / "prompts" / "TEST-PROMPTS.md"
        prompts_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "prompts" / "TEST-PROMPTS.md", prompts_dst)
        return tmp, root, res_dst, prompts_dst

    def _mutate_json(self, path: Path, mutator: Any) -> None:
        doc = json.loads(path.read_text(encoding="utf-8"))
        mutator(doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def _assert_red_with_code(self, root: Path, res_dir: Path, prompts_file: Path, expected_code: str) -> None:
        report = verify_results_directory(res_dir, prompts_file, allowed_root=root)
        self.assertFalse(report.ok, f"Mutation canary failed to trip RED for {expected_code}")
        codes = {f.code for f in report.findings}
        self.assertIn(expected_code, codes, f"Expected {expected_code}, got {sorted(codes)}")

    def test_canary_01_fabricated_speedup_ratio_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for comp in doc["causal_comparisons"]:
                    if comp.get("status") == "ok":
                        comp["speedup_ratio"] = round(float(comp["speedup_ratio"]) + 0.5, 6)
                        return
                raise AssertionError("No ok comparison found to mutate")

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "SPEEDUP_RATIO_MISMATCH")

    def test_canary_02_mismatched_prompt_sha256_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["prompts_manifest"]["prompt_1_prose"]["sha256"] = "0" * 64

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "PROMPT_HASH_MISMATCH")

    def test_canary_03_nan_constant_in_json_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            p = res_dir / "stage1_llama_bench.json"
            raw = p.read_text(encoding="utf-8")
            p.write_text(raw.replace('"weight_size_gib": 18.83', '"weight_size_gib": NaN', 1), encoding="utf-8")
            self._assert_red_with_code(root, res_dir, prompts_file, "MALFORMED_JSON")

    def test_canary_04_missing_stage3_receipt_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            (res_dir / "stage3_tool_eval_short.json").unlink()
            self._assert_red_with_code(root, res_dir, prompts_file, "MISSING_RECEIPT")

    def test_canary_05_host_path_leak_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["model_path"] = "C:\\Users\\leaked_user\\models\\Qwen3.8-27B.gguf"

            self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "HOST_PATH_LEAK")

    def test_canary_06_malformed_json_syntax_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            (res_dir / "environment.json").write_text("{broken json", encoding="utf-8")
            self._assert_red_with_code(root, res_dir, prompts_file, "MALFORMED_JSON")

    def test_canary_07_non_ascii_em_dash_leak_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["hardware"]["gpu_name"] = "RTX 5090 \u2014 Laptop"

            self._mutate_json(res_dir / "environment.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "NON_ASCII_CONTENT")

    def test_canary_08_fabricated_stage3_pass_rate_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for m in doc["models"]:
                    if m.get("status") == "ok":
                        m["pass_rate"] = 0.9999 if float(m["pass_rate"]) < 0.9 else 0.1111
                        return
                raise AssertionError("No ok Stage 3 model found to mutate")

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "PASS_RATE_MISMATCH")

    def test_canary_09_bool_as_int_tampering_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for m in doc["models"]:
                    if m.get("status") == "ok":
                        m["scenarios_passed"] = True
                        return

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "INVALID_SCENARIO_COUNTS")

    def test_canary_10_unexpected_model_outside_allowlist_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["model_id"] = "Excluded-Private-4B"
                doc["models"][0]["model_path"] = "<MODELS_DIR>/excluded-4b.gguf"

            self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "UNEXPECTED_MODEL_ID")

    def test_canary_11_non_loopback_bind_policy_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["benchmark_policy"]["bind_host"] = "0.0.0.0"

            self._mutate_json(res_dir / "environment.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "NON_LOOPBACK_BIND")

    def test_canary_12_vram_idle_hygiene_violation_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["vram_idle_after_mib"] = 12500.0

            self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "VRAM_IDLE_HYGIENE")

    def test_canary_13_duplicate_json_key_bind_host_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            p = res_dir / "environment.json"
            raw = p.read_text(encoding="utf-8")
            mutated = raw.replace(
                '"bind_host": "127.0.0.1"',
                '"bind_host": "0.0.0.0", "bind_host": "127.0.0.1"',
                1,
            )
            self.assertNotEqual(raw, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._assert_red_with_code(root, res_dir, prompts_file, "DUPLICATE_JSON_KEY")

    def test_canary_14_duplicate_json_key_stage3_scenarios_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            p = res_dir / "stage3_tool_eval_short.json"
            raw = p.read_text(encoding="utf-8")
            mutated = raw.replace(
                '"scenarios_passed": 15',
                '"scenarios_passed": 0, "scenarios_passed": 15',
                1,
            )
            self.assertNotEqual(raw, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._assert_red_with_code(root, res_dir, prompts_file, "DUPLICATE_JSON_KEY")

    def test_canary_15_duplicate_json_key_stage2_speedup_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            p = res_dir / "stage2_causal_speculation.json"
            raw = p.read_text(encoding="utf-8")
            mutated = raw.replace(
                '"speedup_ratio": 1.882836',
                '"speedup_ratio": 9.999, "speedup_ratio": 1.882836',
                1,
            )
            self.assertNotEqual(raw, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._assert_red_with_code(root, res_dir, prompts_file, "DUPLICATE_JSON_KEY")

    def test_canary_16_stage2_silent_fallback_detected_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["configs"][1]["effective_settings"]["fallback_detected"] = True

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "SILENT_FALLBACK_DETECTED")

    def test_canary_17_stage2_speculative_inactive_from_log_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["configs"][1]["effective_settings"]["speculative_active_from_log"] = False

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "SPECULATION_NOT_ACTIVE")

    def test_canary_18_stage2_ctx_size_mismatch_and_bool_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate_mismatch(doc: dict[str, Any]) -> None:
                doc["configs"][1]["effective_settings"]["n_ctx"] = 4096

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate_mismatch)
            self._assert_red_with_code(root, res_dir, prompts_file, "CTX_SIZE_MISMATCH")

        tmp2, root2, res_dir2, prompts_file2 = self._clone_workspace()
        with tmp2:
            def mutate_bool(doc: dict[str, Any]) -> None:
                doc["configs"][0]["ctx_size"] = True

            self._mutate_json(res_dir2 / "stage2_causal_speculation.json", mutate_bool)
            self._assert_red_with_code(root2, res_dir2, prompts_file2, "INVALID_CTX_SIZE")

    def test_canary_19_stage2_wiped_draft_forged_pooled_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                cfg_b = doc["configs"][1]
                cfg_b["prompts"][0]["draft_n"] = None
                cfg_b["prompts"][0]["draft_n_accepted"] = None
                cfg_b["prompts"][0]["draft_acceptance_rate"] = None
                cfg_b["pooled_summary"]["total_draft_n"] = 99999
                cfg_b["pooled_summary"]["total_draft_n_accepted"] = 99999
                cfg_b["pooled_summary"]["pooled_draft_acceptance_rate"] = 1.0

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            report = verify_results_directory(res_dir, prompts_file, allowed_root=root)
            self.assertFalse(report.ok)
            codes = {f.code for f in report.findings}
            self.assertIn("INVALID_DRAFT_COUNTS", codes)
            self.assertIn("POOLED_DRAFT_MISMATCH", codes)

    def test_canary_20_stage2_non_speculative_bool_draft_forged_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                cfg_a = doc["configs"][0]
                cfg_a["pooled_summary"]["total_draft_n"] = True
                cfg_a["pooled_summary"]["pooled_draft_acceptance_rate"] = 999.0

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "POOLED_DRAFT_MISMATCH")

    def test_canary_21_stage2_self_comparison_and_truncation_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["causal_comparisons"] = [
                    {
                        "comparison_id": "A_vs_A",
                        "label": "Self comparison",
                        "baseline_config": "A_qwen38_27b_8k_mtp_off",
                        "candidate_config": "A_qwen38_27b_8k_mtp_off",
                        "status": "ok",
                        "baseline_pooled_tg_tps": 32.6695,
                        "candidate_pooled_tg_tps": 32.6695,
                        "speedup_ratio": 1.0,
                        "delta_pct": 0.0,
                        "per_prompt_speedup_ratios": {},
                        "note": None,
                    }
                ]

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            report = verify_results_directory(res_dir, prompts_file, allowed_root=root)
            self.assertFalse(report.ok)
            codes = {f.code for f in report.findings}
            self.assertIn("INVALID_COMPARISON", codes)
            self.assertIn("MISSING_COMPARISONS", codes)

    def test_canary_22_stage2_empty_per_prompt_ratios_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["causal_comparisons"][0]["per_prompt_speedup_ratios"] = {}

            self._mutate_json(res_dir / "stage2_causal_speculation.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "PER_PROMPT_RATIO_MISMATCH")

    def test_canary_23_stage3_forged_overall_score_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for m in doc["models"]:
                    if m["model_id"] == "GPT-OSS-20B-MXFP4":
                        m["overall_score"] = 100.0
                        return
                raise AssertionError("GPT-OSS-20B-MXFP4 not found")

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "OVERALL_SCORE_MISMATCH")

    def test_canary_24_stage3_forged_tool_accuracy_string_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["tool_accuracy"] = "FABRICATED"

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "TOOL_ACCURACY_MISMATCH")

    def test_canary_25_stage3_bool_tps_and_negative_wall_seconds_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["avg_decode_tps"] = True
                doc["models"][0]["total_wall_seconds"] = -999

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            report = verify_results_directory(res_dir, prompts_file, allowed_root=root)
            self.assertFalse(report.ok)
            codes = {f.code for f in report.findings}
            self.assertIn("INVALID_DECODE_TPS", codes)
            self.assertIn("INVALID_WALL_SECONDS", codes)

    def test_canary_26_stage3_duplicate_scenario_ids_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for sc in doc["models"][0]["scenario_results"]:
                    sc["id"] = "TC-01"

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "DUPLICATE_SCENARIO_ID")

    def test_canary_27_stage3_scenario_passed_true_on_fail_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                for m in doc["models"]:
                    for sc in m["scenario_results"]:
                        if sc["status"] == "fail":
                            sc["passed"] = True
                            return
                raise AssertionError("No fail scenario found")

            self._mutate_json(res_dir / "stage3_tool_eval_short.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "SCENARIO_CONSISTENCY_MISMATCH")

    def test_canary_28_host_path_file_uri_and_embedded_posix_trips_red(self) -> None:
        for bad_val in (
            "file:///home/alice/secret.gguf",
            "path=/home/alice/secret.gguf",
            "path=/Users/alice/secret.gguf",
        ):
            tmp, root, res_dir, prompts_file = self._clone_workspace()
            with tmp:
                def mutate(doc: dict[str, Any], val: str = bad_val) -> None:
                    doc["models"][0]["error"] = val

                self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
                self._assert_red_with_code(root, res_dir, prompts_file, "HOST_PATH_LEAK")

    def test_canary_29_host_path_non_users_windows_drive_trips_red(self) -> None:
        for bad_val in (
            "D:" + "\\private_models\\secret.gguf",
            "D:" + "/private_models/secret.gguf",
        ):
            tmp, root, res_dir, prompts_file = self._clone_workspace()
            with tmp:
                def mutate(doc: dict[str, Any], val: str = bad_val) -> None:
                    doc["models"][0]["error"] = val

                self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
                self._assert_red_with_code(root, res_dir, prompts_file, "HOST_PATH_LEAK")

    def test_canary_30_host_path_and_forbidden_token_in_json_key_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["C:" + "\\Users\\alice\\leaked_key"] = "harmless"

            self._mutate_json(res_dir / "environment.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "HOST_PATH_LEAK")

        tmp2, root2, res_dir2, prompts_file2 = self._clone_workspace()
        with tmp2:
            def mutate_tok(doc: dict[str, Any]) -> None:
                doc["secret_forbidden_key"] = "ok"

            self._mutate_json(res_dir2 / "environment.json", mutate_tok)
            report = verify_results_directory(
                res_dir2,
                prompts_file2,
                allowed_root=root2,
                extra_forbidden=("secret_forbidden",),
            )
            self.assertFalse(report.ok)
            self.assertIn("FORBIDDEN_TOKEN_LEAK", {f.code for f in report.findings})

    def test_canary_31_stage1_wrong_shape_and_bool_exit_code_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["models"][0]["exit_code"] = True
                doc["models"][0]["pp512"]["n_prompt"] = 1
                doc["models"][0]["tg128"]["n_gen"] = 1

            self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
            report = verify_results_directory(res_dir, prompts_file, allowed_root=root)
            self.assertFalse(report.ok)
            codes = {f.code for f in report.findings}
            self.assertIn("INVALID_EXIT_CODE", codes)
            self.assertIn("INVALID_METRIC_SHAPE", codes)

    def test_canary_32_cross_receipt_build_and_driver_mismatch_trips_red(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            def mutate(doc: dict[str, Any]) -> None:
                doc["llama_cpp_build"] = 99999
                doc["driver_version"] = "999.99"

            self._mutate_json(res_dir / "stage1_llama_bench.json", mutate)
            self._assert_red_with_code(root, res_dir, prompts_file, "CROSS_RECEIPT_PARITY_MISMATCH")

    def test_canary_33_utf8_bom_json_trips_explicit_code(self) -> None:
        tmp, root, res_dir, prompts_file = self._clone_workspace()
        with tmp:
            p = res_dir / "environment.json"
            text = p.read_text(encoding="utf-8")
            p.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
            self._assert_red_with_code(root, res_dir, prompts_file, "UTF8_BOM_DETECTED")


if __name__ == "__main__":
    unittest.main()
