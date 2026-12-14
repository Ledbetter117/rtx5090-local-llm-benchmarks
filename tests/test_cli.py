"""CLI integration tests for verify-results, summarize, selftest, and error exit codes."""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rtx5090_benchmarks.cli import main  # noqa: E402


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_selftest_json_exits_zero(self) -> None:
        code, stdout, _ = self._run_cli(["selftest", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertGreaterEqual(payload["checks_passed"], 3)

    def test_verify_results_json_exits_zero_on_committed_data(self) -> None:
        code, stdout, _ = self._run_cli([
            "verify-results",
            "--results-dir", str(REPO_ROOT / "results"),
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
            "--allowed-root", str(REPO_ROOT),
            "--json",
        ])
        self.assertEqual(code, 0, stdout)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["error_count"], 0)

    def test_summarize_json_and_text_exit_zero(self) -> None:
        code_j, stdout_j, _ = self._run_cli([
            "summarize",
            "--results-dir", str(REPO_ROOT / "results"),
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
            "--json",
        ])
        self.assertEqual(code_j, 0)
        data = json.loads(stdout_j)
        self.assertTrue(data["verified"])

        code_t, stdout_t, _ = self._run_cli([
            "summarize",
            "--results-dir", str(REPO_ROOT / "results"),
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
        ])
        self.assertEqual(code_t, 0)
        self.assertIn("Stage 1", stdout_t)
        self.assertIn("Stage 2", stdout_t)
        self.assertIn("Stage 3", stdout_t)
        self.assertIn("-0.05%", stdout_t)
        self.assertNotIn("-0.06%", stdout_t)

    def test_global_json_flag_before_subcommand(self) -> None:
        code_s, out_s, _ = self._run_cli(["--json", "selftest"])
        self.assertEqual(code_s, 0, out_s)
        payload_s = json.loads(out_s)
        self.assertTrue(payload_s["ok"])
        self.assertGreaterEqual(payload_s["checks_passed"], 4)

        code_v, out_v, _ = self._run_cli([
            "--json",
            "verify-results",
            "--results-dir", str(REPO_ROOT / "results"),
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
            "--allowed-root", str(REPO_ROOT),
        ])
        self.assertEqual(code_v, 0, out_v)
        self.assertTrue(json.loads(out_v)["ok"])

        code_sum, out_sum, _ = self._run_cli([
            "--json",
            "summarize",
            "--results-dir", str(REPO_ROOT / "results"),
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
        ])
        self.assertEqual(code_sum, 0, out_sum)
        self.assertTrue(json.loads(out_sum)["verified"])

    def test_summarize_handles_valid_error_status_rows_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cli_err_rows_") as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            shutil.copytree(REPO_ROOT / "results", res_dir)
            prompts_dst = root / "prompts" / "TEST-PROMPTS.md"
            prompts_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / "prompts" / "TEST-PROMPTS.md", prompts_dst)

            # Mutate Stage 1 model 0 to valid error status with None peak VRAM & metrics
            s1_path = res_dir / "stage1_llama_bench.json"
            s1 = json.loads(s1_path.read_text(encoding="utf-8"))
            s1["models"][0]["status"] = "error"
            s1["models"][0]["error"] = "Simulated Stage 1 OOM error"
            s1["models"][0]["vram_peak_mib"] = None
            s1["models"][0]["pp512"] = None
            s1["models"][0]["tg128"] = None
            s1_path.write_text(json.dumps(s1, indent=2), encoding="utf-8")

            # Mutate Stage 3 model 0 to valid error status with None pass_rate/score/tps
            s3_path = res_dir / "stage3_tool_eval_short.json"
            s3 = json.loads(s3_path.read_text(encoding="utf-8"))
            s3["models"][0]["status"] = "error"
            s3["models"][0]["error"] = "Simulated Stage 3 server startup timeout"
            s3["models"][0]["vram_peak_mib"] = None
            s3["models"][0]["pass_rate"] = None
            s3["models"][0]["overall_score"] = None
            s3["models"][0]["avg_decode_tps"] = None
            s3_path.write_text(json.dumps(s3, indent=2), encoding="utf-8")

            code_v, out_v, _ = self._run_cli([
                "verify-results",
                "--results-dir", str(res_dir),
                "--prompts-file", str(prompts_dst),
                "--allowed-root", str(root),
                "--json",
            ])
            self.assertEqual(code_v, 0, out_v)
            self.assertTrue(json.loads(out_v)["ok"])

            code_t, out_t, err_t = self._run_cli([
                "summarize",
                "--results-dir", str(res_dir),
                "--prompts-file", str(prompts_dst),
                "--allowed-root", str(root),
            ])
            self.assertEqual(code_t, 0, err_t)
            self.assertIn("status=error", out_t)
            self.assertIn("N/A", out_t)

            code_j, out_j, _ = self._run_cli([
                "--json",
                "summarize",
                "--results-dir", str(res_dir),
                "--prompts-file", str(prompts_dst),
                "--allowed-root", str(root),
            ])
            self.assertEqual(code_j, 0, out_j)
            self.assertTrue(json.loads(out_j)["verified"])

    def test_invalid_inputs_exit_code_2(self) -> None:
        code_empty, _, _ = self._run_cli([])
        self.assertEqual(code_empty, 2)

        with tempfile.TemporaryDirectory() as tmp:
            code_missing, stdout_m, _ = self._run_cli([
                "verify-results",
                "--results-dir", tmp,
                "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
                "--json",
            ])
            self.assertEqual(code_missing, 2)
            payload = json.loads(stdout_m)
            self.assertFalse(payload["ok"])

            code_sum, stdout_s, _ = self._run_cli([
                "summarize",
                "--results-dir", tmp,
                "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
                "--json",
            ])
            self.assertEqual(code_sum, 2)
            self.assertFalse(json.loads(stdout_s)["verified"])

    def test_path_traversal_flag_exits_code_2(self) -> None:
        code, stdout, _ = self._run_cli([
            "verify-results",
            "--results-dir", "../outside",
            "--prompts-file", str(REPO_ROOT / "prompts" / "TEST-PROMPTS.md"),
            "--allowed-root", str(REPO_ROOT),
            "--json",
        ])
        self.assertEqual(code, 2)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertTrue(any(f["code"] == "PATH_TRAVERSAL_REFUSED" for f in payload["findings"]))


if __name__ == "__main__":
    unittest.main()
