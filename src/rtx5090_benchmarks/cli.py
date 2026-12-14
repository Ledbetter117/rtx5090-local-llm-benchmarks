"""Command-line interface for verifying and summarizing RTX 5090 benchmark receipts."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from .verifier import (
    VerificationReport,
    summarize_results,
    verify_results_directory,
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _run_selftest() -> dict[str, Any]:
    """Run built-in synthetic positive and negative verification self-checks."""
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rtx5090_selftest_") as tmp:
        root = Path(tmp)
        prompts_file = root / "TEST-PROMPTS.md"
        prompts_file.write_text(
            "## 1. Prose / research-planning workload\n\nProse prompt.\n\n"
            "## 2. Structured generation workload\n\nStructured prompt.\n\n"
            "## 3. Coding / problem-solving workload\n\nCoding prompt.\n",
            encoding="utf-8",
        )
        res_dir = root / "results"
        res_dir.mkdir()

        # Check 1: Missing receipts must fail deterministically
        rep_missing = verify_results_directory(res_dir, prompts_file, allowed_root=root)
        checks.append({
            "name": "missing_receipts_rejected",
            "passed": (not rep_missing.ok) and any(f.code == "MISSING_RECEIPT" for f in rep_missing.findings),
        })

        # Check 2: Path traversal must be refused
        rep_trav = verify_results_directory(Path("../outside"), prompts_file, allowed_root=root)
        checks.append({
            "name": "path_traversal_refused",
            "passed": (not rep_trav.ok) and any(f.code == "PATH_TRAVERSAL_REFUSED" for f in rep_trav.findings),
        })

        # Check 3: Malformed / NaN JSON must be rejected strictly
        (res_dir / "environment.json").write_text('{"vram_total_mib": NaN}', encoding="utf-8")
        rep_nan = verify_results_directory(res_dir, prompts_file, allowed_root=root)
        checks.append({
            "name": "nan_json_rejected",
            "passed": (not rep_nan.ok) and any(f.code == "MALFORMED_JSON" for f in rep_nan.findings),
        })

        # Check 4: Duplicate JSON keys must be rejected strictly
        (res_dir / "environment.json").write_text(
            '{"bind_host": "0.0.0.0", "bind_host": "127.0.0.1"}',
            encoding="utf-8",
        )
        rep_dup = verify_results_directory(res_dir, prompts_file, allowed_root=root)
        checks.append({
            "name": "duplicate_json_key_rejected",
            "passed": (not rep_dup.ok) and any(f.code == "DUPLICATE_JSON_KEY" for f in rep_dup.findings),
        })

    all_ok = all(c["passed"] for c in checks)
    return {"ok": all_ok, "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["passed"]), "checks": checks}


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_summary_text(summary: dict[str, Any]) -> str:
    lines = [
        f"GPU: {summary['gpu']} (Driver {summary['driver']})",
        f"llama.cpp: b{summary['llama_cpp_build']} ({summary['llama_cpp_commit']})",
        "",
        "Stage 1 (llama-bench pp512 / tg128, q8_0 KV, FA on):",
    ]
    for m in summary["stage1_models"]:
        weight = m.get("weight_size_gib")
        weight_str = f"{float(weight):.3f} GiB" if _is_num(weight) else "N/A"
        pp_val = m.get("pp512_tps")
        tg_val = m.get("tg128_tps")
        vram_val = m.get("vram_peak_mib")
        pp_str = f"{pp_val} tok/s" if _is_num(pp_val) else "N/A"
        tg_str = f"{tg_val} tok/s" if _is_num(tg_val) else "N/A"
        vram_str = f"{float(vram_val):.0f} MiB" if _is_num(vram_val) else "N/A"
        status = m.get("status", "ok")
        if status == "error":
            lines.append(
                f"  - {m['model_id']}: status=error | {weight_str} | "
                f"pp512={pp_str} | tg128={tg_str} | peak_vram={vram_str}"
            )
        else:
            lines.append(
                f"  - {m['model_id']}: {weight_str} | "
                f"pp512={pp_str} | tg128={tg_str} | peak_vram={vram_str}"
            )
    lines.append("")
    lines.append("Stage 2 (Causal Speculation & Context Comparisons):")
    for c in summary["stage2_comparisons"]:
        b_tps = c.get("baseline_pooled_tg_tps")
        c_tps = c.get("candidate_pooled_tg_tps")
        ratio = c.get("speedup_ratio")
        delta = c.get("delta_pct")
        if c.get("status") == "ok" and _is_num(b_tps) and _is_num(c_tps) and _is_num(ratio):
            # Recompute unrounded display percentage from pooled tok/s to avoid double-rounding.
            if float(b_tps) > 0:
                disp_delta = ((float(c_tps) - float(b_tps)) / float(b_tps)) * 100.0
            elif _is_num(delta):
                disp_delta = float(delta)
            else:
                disp_delta = 0.0
            lines.append(
                f"  - {c['comparison_id']}: {b_tps} -> "
                f"{c_tps} tok/s ({float(ratio):.4f}x, {disp_delta:+.2f}%)"
            )
        else:
            lines.append(f"  - {c['comparison_id']}: unavailable")
    lines.append("")
    lines.append("Stage 3 (tool-eval-bench --short, seed=42):")
    for m in summary["stage3_tool_eval"]:
        status = m.get("status", "ok")
        pr = m.get("pass_rate")
        score = m.get("overall_score")
        tps = m.get("avg_decode_tps")
        passed = m.get("scenarios_passed")
        total = m.get("scenarios_total")
        rate_str = f"{float(pr) * 100.0:.1f}%" if (status == "ok" and _is_num(pr)) else "N/A"
        score_str = f"{score}" if (status == "ok" and _is_num(score)) else "N/A"
        tps_str = f"{tps}" if (status == "ok" and _is_num(tps)) else "N/A"
        counts_str = f"{passed}/{total}" if (status == "ok" and passed is not None and total is not None) else "N/A"
        if status == "error":
            lines.append(
                f"  - {m['model_id']}: status=error | {counts_str} ({rate_str}) | "
                f"score={score_str} | avg_tps={tps_str}"
            )
        else:
            lines.append(
                f"  - {m['model_id']}: {counts_str} ({rate_str}) | "
                f"score={score_str} | avg_tps={tps_str}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    root = default_repo_root()
    parser = argparse.ArgumentParser(
        prog="rtx5090-bench-verify",
        description="Deterministic verifier and summarizer for controlled RTX 5090 LLM benchmarks.",
    )
    parser.add_argument("--json", dest="json_global", action="store_true", help="Emit machine-readable JSON output")
    sub = parser.add_subparsers(dest="command")

    p_verify = sub.add_parser("verify-results", help="Verify results/*.json against prompts and math invariants.")
    p_verify.add_argument("--results-dir", default=str(root / "results"), help="Directory containing receipt JSON files")
    p_verify.add_argument("--prompts-file", default=str(root / "prompts" / "TEST-PROMPTS.md"), help="Canonical prompts markdown file")
    p_verify.add_argument("--allowed-root", default=None, help="Optional confining root directory for path-traversal checks")
    p_verify.add_argument("--json", dest="json_sub", action="store_true", help="Emit machine-readable JSON output")

    p_sum = sub.add_parser("summarize", help="Verify and print a concise summary of benchmark receipts.")
    p_sum.add_argument("--results-dir", default=str(root / "results"), help="Directory containing receipt JSON files")
    p_sum.add_argument("--prompts-file", default=str(root / "prompts" / "TEST-PROMPTS.md"), help="Canonical prompts markdown file")
    p_sum.add_argument("--allowed-root", default=None, help="Optional confining root directory for path-traversal checks")
    p_sum.add_argument("--json", dest="json_sub", action="store_true", help="Emit machine-readable JSON output")

    p_self = sub.add_parser("selftest", help="Run built-in verifier self-checks.")
    p_self.add_argument("--json", dest="json_sub", action="store_true", help="Emit machine-readable JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help(sys.stderr)
        return 2

    use_json = bool(getattr(args, "json_global", False) or getattr(args, "json_sub", False))

    if args.command == "selftest":
        res = _run_selftest()
        if use_json:
            print(json.dumps(res, indent=2, ensure_ascii=True))
        else:
            status = "PASS" if res["ok"] else "FAIL"
            print(f"selftest: {status} ({res['checks_passed']}/{res['checks_total']})")
        return 0 if res["ok"] else 2

    allowed_root = Path(args.allowed_root) if getattr(args, "allowed_root", None) else None
    results_dir = Path(args.results_dir)
    prompts_file = Path(args.prompts_file)

    if args.command == "verify-results":
        report: VerificationReport = verify_results_directory(results_dir, prompts_file, allowed_root=allowed_root)
        if use_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=True))
        else:
            status = "PASS" if report.ok else "FAIL"
            print(f"verify-results: {status} (checked={len(report.checked_files)}, errors={len(report.findings)})")
            for f in report.findings:
                print(f"  [{f.code}] {f.artifact}: {f.message}", file=sys.stderr)
        return 0 if report.ok else 2

    if args.command == "summarize":
        try:
            summary = summarize_results(results_dir, prompts_file, allowed_root=allowed_root)
        except ValueError as exc:
            if use_json:
                print(json.dumps({"verified": False, "error": str(exc)}, indent=2, ensure_ascii=True))
            else:
                print(f"summarize error: {exc}", file=sys.stderr)
            return 2
        if use_json:
            print(json.dumps(summary, indent=2, ensure_ascii=True))
        else:
            print(_format_summary_text(summary))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
