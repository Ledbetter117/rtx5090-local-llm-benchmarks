<div align="center">
  <img src="assets/social-banner.png" alt="RTX 5090 Local LLM Benchmarks: Controlled 3-stage llama.cpp b13121 hardware, causal speculation, and tool-use reliability study" width="100%" />
</div>

# rtx5090-local-llm-benchmarks

Controlled, reproducible 3-stage local LLM benchmark suite, serving forensics journals, and deterministic offline receipt verifier for an **NVIDIA GeForce RTX 5090 Laptop GPU (24 GB VRAM)** running **`llama.cpp b13121`** (`CUDA 13.3 / SM 120`, commit `274bb18ba`) and **`tool-eval-bench`** (pinned commit `b081709d`).

Every local measurement in `results/` was executed on live local hardware on **December 14, 2026** with strict loopback binding (`127.0.0.1`), single-model residency, verified `CUDA0` backend preflight, `< 3,000 MiB` `nvidia-smi` idle VRAM checks between every run, and deterministic SHA-256 prompt verification.

---

## Headline Measured Results (`RTX 5090 Laptop 24 GB`, `llama.cpp b13121`)

<div align="center">
  <img src="assets/chart-speed-vs-utility.png" alt="Causal speculation speedups (MTP-2, MTP-4, DFlash) and Speed-vs-Verified-Utility Quadrant derived directly from results JSON receipts" width="100%" />
</div>

### Stage 1: Hardware Baseline (`llama-bench`, `pp512` / `tg128`, `r=3`, `q8_0` KV, FA on)

| Model | Quant / Params | Disk (GiB) | `pp512` (tok/s) | `tg128` (tok/s) | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `GPT-OSS-20B-MXFP4` | MoE `20.9B` MXFP4 | 11.278 | 10,873.21 | **214.77** | 13,148 |
| `flint-UD-Q3_K_XL` | MoE `39.8B` Q3_K | 17.225 | 6,197.27 | **201.36** | 19,436 |
| `Gemma-4-E4B-Q8_K_P` | `7.5B` Q8_0 | 7.575 | **15,373.75** | 115.16 | 7,238 |
| `Nemotron-3.5-Bolt-E4B-BF16` | `7.5B` BF16 | 14.019 | 10,610.67 | 70.68 | 11,236 |
| `Nanbeige4.3-33B-IQ4_XS` | Dense `33.1B` IQ4_XS | 17.355 | 1,818.68 | 36.03 | 19,336 |
| `Qwen3.8-27B-Q5_K_P` | Dense `27.3B` Q5_K | 18.830 | 1,728.63 | 32.76 | 20,548 |

### Stage 2: Matched Causal Speculation & Context Sweep (`TEST-PROMPTS.md`, `temp=0`, `seed=42`)

| Causal Pair | Baseline (tok/s) | Candidate (tok/s) | Speedup | Draft Accept | Peak VRAM Delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.8-27B` 8K: **MTP-2 vs OFF** | 32.67 | **61.51** | **`1.8828x`** (`+88.28%`) | 64.01% | +836 MiB |
| `Qwen3.8-27B` 8K: **MTP-4 vs OFF** | 32.67 | **76.32** | **`2.3360x`** (`+133.60%`) | 52.22% | +845 MiB |
| `Qwen3.8-27B` 32K: **MTP-2 vs OFF** | 32.71 | **61.48** | **`1.8793x`** (`+87.93%`) | 64.01% | +930 MiB |
| `Qwen3.8-27B` MTP OFF: **32K vs 8K** | 32.67 | 32.71 | `1.0013x` (`+0.13%`) | N/A | +917 MiB |
| `Nemotron-3.5-Bolt` 8K: **DFlash ON vs OFF** | 72.20 | **208.18** | **`2.8832x`** (`+188.32%`) | 42.95% | +588 MiB |

### Stage 3: Real Tool-Use Reliability Quadrant (`tool-eval-bench --short`, 15 scenarios, `seed=42`)

| Model | Avg Decode (`tok/s`) | Pass / Partial / Fail | Score (`100`) | Wall Time (s) | Key Failure Modes |
| :--- | ---: | :---: | ---: | ---: | :--- |
| **`Qwen3.8-27B-Q5_K_P`** | 32.52 | **`15 / 0 / 0`** | **`100.0`** | 145.38 | None |
| **`Nemotron-3.5-Bolt-E4B-BF16`** | 73.17 | `12 / 3 / 0` | **`90.0`** | 108.94 | Partials on `TC-03`, `TC-11`, `TC-14` |
| **`Gemma-4-E4B-Q8_K_P`** | 109.66 | `11 / 2 / 2` | **`80.0`** | 84.72 | Fails `TC-10`, `TC-12` (restraint/refusal) |
| **`GPT-OSS-20B-MXFP4`** | **196.45** | `11 / 2 / 2` | **`80.0`** | 43.04 | Fails `TC-05`, `TC-12` (`25.4 s` loop) |

**Core Takeaway:** Raw token speed (`196.45 tok/s` vs `32.52 tok/s`) inverted verified tool reliability (`80.0` vs `100.0`). Pairing `Qwen3.8-27B`'s `15/15` tool accuracy with Stage 2's causal `MTP-4` (`76.32 tok/s`, `2.34x`) delivers the highest verified utility on a 24 GB RTX 5090 Laptop.

---

## Engineering Journals

1. **[Journal 01: Persisted Settings Are Not Loaded Settings](docs/JOURNAL-01_Persisted-Settings-Are-Not-Loaded-Settings.md)** - Forensic postmortem of 5 silent local-serving failure modes (`use_saved_settings=false` & empty-variant UI shadowing, requested vs. effective speculation masking, thread-scoped `toolsEnabled=false` shadowing, misleading layer-offload counts under VRAM spill, and missing CUDA runtime DLL silent CPU fallback). Historical Nov 2026 (`b11980`..`b12631`) diagnostics are strictly dated and separated from the Dec 14, 2026 (`b13121`) sweep.
2. **[Journal 02: Speed vs. Verified Utility on RTX 5090 (`b13121`)](docs/JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md)** - Full analysis of Stages 1-3, a disciplined "How to Audit 700 tok/s Community Claims" guide (with all external `Basalt` / `Qwen4` / `qwen4_fast` / `Strata` / `qvb8` figures explicitly labeled **SOURCE-REPORTED (NOT LOCALLY EXECUTED)**), and mandatory Honest Limitations.

---

## Repository Structure

```text
rtx5090-local-llm-benchmarks/
  docs/
    JOURNAL-01_Persisted-Settings-Are-Not-Loaded-Settings.md
    JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md
  prompts/
    TEST-PROMPTS.md                  # Clean synthetic prompts + SHA-256 manifest
  results/
    environment.json                 # Hardware, driver, CUDA0 & llama.cpp b13121 receipt
    stage1_llama_bench.json          # 6-model pp512/tg128 baseline + VRAM telemetry
    stage2_causal_speculation.json   # 7-config A..G causal MTP/DFlash/context sweep
    stage3_tool_eval_short.json      # 4-model tool-eval-bench --short receipts
  src/rtx5090_benchmarks/
    runner.py                        # CLI-parameterized 3-stage loopback GPU runner
    verifier.py                      # Deterministic math, hash, schema & hygiene gate
    cli.py                           # verify-results, summarize, selftest CLI
  tests/
    test_verifier.py                 # Unit tests for parser, guards, and receipts
    test_runner.py                   # Runner loopback, URL, allowlist & b13121 log tests
    test_cli.py                      # CLI integration, error-row & exit-code-2 tests
    test_mutation_canaries.py        # 33 planted-defect mutation canaries
```

---

## Quick Verification (Zero GPU Required, Standard Library Only)

```bash
# Run unit tests + 33 planted-defect mutation canaries (no PYTHONPATH needed)
python -B -m unittest discover -s tests -v

# Verify all committed benchmark receipts against prompt SHA-256 & arithmetic invariants
PYTHONPATH=src python -B -m rtx5090_benchmarks verify-results --json

# Run built-in verifier selftest
PYTHONPATH=src python -B -m rtx5090_benchmarks selftest --json

# Print concise verified summary across Stages 1-3
PYTHONPATH=src python -B -m rtx5090_benchmarks summarize
```

---

## Reproducing the GPU Sweep Locally

`runner.py` contains zero hardcoded host paths. Supply your local `llama.cpp` release directory, optional CUDA DLL directory (required on Windows setups where `cudart64_13.dll` lives inside a Python venv), a local JSON model manifest, and an output directory:

```bash
PYTHONPATH=src python -B -m rtx5090_benchmarks.runner \
  --bin-dir /path/to/llama.cpp/build/bin/Release \
  --cuda-dll-dir /path/to/cuda/dlls \
  --models-manifest /path/to/local_models_manifest.json \
  --prompts-file prompts/TEST-PROMPTS.md \
  --tool-eval-exe /path/to/tool-eval-bench \
  --tool-eval-commit b081709d44b6b37c1ec62bd107a09f72e19352e1 \
  --out-dir results \
  --stage all
```

## Authorship & Review Disclosure

All local GPU benchmarks in `results/` were executed directly on the author's RTX 5090 Laptop hardware; the benchmark harness (`runner.py`), offline verifier (`verifier.py`), test suite, and journal prose were authored and refined with AI coding and writing assistance under direct author supervision and deterministic verification. This repository has **not** undergone independent external human peer review.

## License

MIT License. Copyright (c) 2026 Galen Coulter-Ledbetter.
