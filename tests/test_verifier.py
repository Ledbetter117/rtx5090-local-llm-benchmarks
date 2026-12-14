"""Unit tests for the deterministic RTX 5090 benchmark verifier and prompt parser."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rtx5090_benchmarks.runner import load_prompts_from_markdown, sanitize_text  # noqa: E402
from rtx5090_benchmarks.verifier import (  # noqa: E402
    is_finite_number,
    is_strict_int,
    summarize_results,
    validate_safe_path,
    verify_results_directory,
)


class TestVerifierAndHelpers(unittest.TestCase):
    def test_prompts_markdown_parses_three_canonical_prompts(self) -> None:
        prompts = load_prompts_from_markdown(REPO_ROOT / "prompts" / "TEST-PROMPTS.md")
        self.assertEqual(set(prompts.keys()), {"prompt_1_prose", "prompt_2_structured", "prompt_3_coding"})
        for pid, info in prompts.items():
            self.assertEqual(len(info["sha256"]), 64, f"Expected 64-hex sha256 for {pid}")
            self.assertGreater(info["char_len"], 100)
            self.assertTrue(all(ord(ch) <= 127 for ch in info["text"]), f"Non-ASCII in {pid}")

    def test_strict_type_guards_reject_booleans_and_non_finite(self) -> None:
        self.assertTrue(is_strict_int(42))
        self.assertFalse(is_strict_int(True))
        self.assertFalse(is_strict_int(False))
        self.assertFalse(is_strict_int(42.0))
        self.assertTrue(is_finite_number(3.14))
        self.assertFalse(is_finite_number(True))
        self.assertFalse(is_finite_number(float("nan")))
        self.assertFalse(is_finite_number(float("inf")))
        self.assertFalse(is_finite_number(float("-inf")))

    def test_sanitize_text_scrubs_host_paths_and_dashes(self) -> None:
        raw = "Loaded C:\\Users\\example_user\\models\\foo.gguf \u2014 ok from /home/devuser/bin"
        clean = sanitize_text(raw)
        self.assertNotIn("example_user", clean)
        self.assertNotIn("devuser", clean)
        self.assertNotIn("\u2014", clean)
        self.assertIn("<USER_HOME>", clean)

    def test_validate_safe_path_rejects_traversal_and_null_bytes(self) -> None:
        with self.assertRaises(ValueError):
            validate_safe_path(Path("../outside"), allowed_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            validate_safe_path(Path("results/env\x00.json"), allowed_root=REPO_ROOT)
        resolved = validate_safe_path(REPO_ROOT / "results", allowed_root=REPO_ROOT)
        self.assertEqual(resolved, (REPO_ROOT / "results").resolve())

    def test_committed_results_verify_cleanly(self) -> None:
        report = verify_results_directory(
            REPO_ROOT / "results",
            REPO_ROOT / "prompts" / "TEST-PROMPTS.md",
            allowed_root=REPO_ROOT,
        )
        self.assertTrue(report.ok, f"Verification failed with findings: {report.findings}")
        self.assertEqual(len(report.checked_files), 4)
        self.assertEqual(report.summary["stage1"]["models_total"], 6)
        self.assertEqual(report.summary["stage2"]["configs_total"], 7)
        self.assertEqual(report.summary["stage3"]["models_total"], 4)

    def test_summarize_results_returns_structured_verified_summary(self) -> None:
        summary = summarize_results(
            REPO_ROOT / "results",
            REPO_ROOT / "prompts" / "TEST-PROMPTS.md",
            allowed_root=REPO_ROOT,
        )
        self.assertTrue(summary["verified"])
        self.assertEqual(len(summary["stage1_models"]), 6)
        self.assertEqual(len(summary["stage3_tool_eval"]), 4)


if __name__ == "__main__":
    unittest.main()
