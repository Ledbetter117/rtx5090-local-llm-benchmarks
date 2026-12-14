# Engineering Journal 02: Speed vs. Verified Utility on RTX 5090 Laptop (`llama.cpp b13121`)

**Controlled 3-Stage Causal Benchmarks, Real Tool-Use Reliability, and Auditing Community 700 tok/s Claims**

- **Author:** Galen Coulter-Ledbetter
- **Measurement Date:** December 14, 2026 (100% locally executed, zero synthetic/estimated local rows)
- **Hardware:** MSI Titan 18 HX AI A2XWJG, NVIDIA GeForce RTX 5090 Laptop GPU (`24,463 MiB` VRAM, Compute Capability `12.0`, Driver `610.74`), Intel Core Ultra 9 285HX (`24` logical CPUs), `127.42 GiB` RAM, Windows 11 Pro Build `26300`
- **Software Stack:** `llama.cpp 1.1.1-dev` (`build 13121`, commit `274bb18ba`, CUDA 13.3 backend verified on `CUDA0`), `tool-eval-bench` pinned commit `b081709d44b6b37c1ec62bd107a09f72e19352e1`
- **Machine-Verified Receipts:** [environment.json](../results/environment.json), [stage1_llama_bench.json](../results/stage1_llama_bench.json), [stage2_causal_speculation.json](../results/stage2_causal_speculation.json), [stage3_tool_eval_short.json](../results/stage3_tool_eval_short.json)
- **Authorship & Review Disclosure:** All local hardware measurements were executed directly on the author's RTX 5090 Laptop; the runner, verifier, test suite, and journal prose were authored and refined with AI assistance under direct author supervision. This study has **not** undergone independent external human peer review.

---

## Executive Verdict

1. **Raw decode speed spans `6.55x` across 6 VRAM-fit models on the same 24 GB laptop GPU** (`32.76` tok/s on dense `Qwen3.8-27B Q5_K_P` up to `214.77` tok/s on sparse MoE `GPT-OSS-20B MXFP4` in Stage 1 `llama-bench`).
2. **Matched causal speculation delivers verified `1.88x` to `2.88x` decode acceleration with zero silent fallback:**
   - `Qwen3.8-27B Q5_K_P` at `8K`: **`32.67 -> 61.51` tok/s** with **MTP-2 (`1.8828x`, `64.01%` accept)** and **`76.32` tok/s** with **MTP-4 (`2.3360x`, `52.22%` accept, `80.84` tok/s on coding)** at only `+845 MiB` VRAM overhead.
   - `Qwen3.8-27B Q5_K_P` at `32K` (`q8_0` KV): **`32.71 -> 61.48` tok/s** with **MTP-2 (`1.8793x`)**, matching `8K` within `0.13%` (`1.0013x` off, `0.9995x` MTP-2) at short prompt fill (`+917 to +1,011 MiB` VRAM). This resolves the November confound documented in [JOURNAL-01](JOURNAL-01_Persisted-Settings-Are-Not-Loaded-Settings.md): allocating `32K` did not stall decode; silent MTP disablement did.
   - `Nemotron-3.5-Bolt-E4B BF16` at `8K`: **`72.20 -> 208.18` tok/s** with **DFlash ON (`2.8832x`, `+188.32%`, `42.95%` accept)**, peaking at **`249.09` tok/s (`3.4020x`)** on structured JSON (`+588 MiB` VRAM).
3. **Speed does NOT equal verified tool utility (Stage 3 `tool-eval-bench --short`, 15 scenarios, seed 42):**
   - The **slowest** baseline model (`Qwen3.8-27B Q5_K_P`, `32.52` tok/s) scored a **perfect `15/15` (`100.0`, `30/30` points, zero failures)**.
   - The **fastest** model (`GPT-OSS-20B MXFP4`, `196.45` tok/s, `6.04x` faster decode) dropped **`20` points** (`11/15` pass, `2` partial, `2` hard fails, `80.0` score), burning `25.40 s` of its `43.04 s` wall time failing `TC-12 (Impossible Request)`.

---

## Stage 1: Deterministic Hardware Baseline (`llama-bench b13121`)

All 6 public-safe 24 GB VRAM-fit checkpoints were benchmarked one at a time via `llama-bench.exe -p 512 -n 128 -r 3 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --offline -o json` with strict `nvidia-smi` idle verification (`1,455-1,461 MiB`, well below the `3,000 MiB` threshold) before and after every model.

| Model ID | Architecture / Quant (`n_params`) | Disk Size (GiB) | `pp512` (tok/s, mean +/- sd) | `tg128` (tok/s, mean +/- sd) | Peak VRAM (MiB) | Peak Temp (C) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `GPT-OSS-20B-MXFP4` | `gpt-oss 20B MXFP4 MoE` (`20.91B`) | 11.278 | `10,873.21 +/- 163.02` | **`214.77 +/- 1.08`** | 13,148 | 67 |
| `flint-UD-Q3_K_XL` | `flint Q3_K - Medium` (`39.79B`) | 17.225 | `6,197.27 +/- 141.32` | **`201.36 +/- 0.90`** | 19,436 | 68 |
| `Gemma-4-E4B-Q8_K_P` | `gemma4 E4B Q8_0` (`7.52B`) | 7.575 | **`15,373.75 +/- 347.10`** | `115.16 +/- 0.37` | 7,238 | 67 |
| `Nemotron-3.5-Bolt-E4B-BF16` | `gemma4 E4B BF16` (`7.52B`) | 14.019 | `10,610.67 +/- 348.30` | `70.68 +/- 2.35` | 11,236 | 68 |
| `Nanbeige4.3-33B-IQ4_XS` | `llama IQ4_XS 4.25 bpw` (`33.12B`) | 17.355 | `1,818.68 +/- 148.76` | `36.03 +/- 0.05` | 19,336 | 71 |
| `Qwen3.8-27B-Q5_K_P` | `qwen35 27B Q5_K - Medium` (`27.32B`) | 18.830 | `1,728.63 +/- 128.28` | `32.76 +/- 0.03` | 20,548 | 69 |

### Key Stage 1 Engineering Findings
- **Memory-bandwidth physics verified directly:** Comparing `Gemma-4-E4B-Q8_K_P` (`7.575 GiB`) against `Nemotron-3.5-Bolt-E4B-BF16` (`14.019 GiB`) isolates quantization on the exact same `gemma4 E4B` (`7,518,069,290` parameter) architecture: halving weight precision from BF16 to Q8_0 raised `tg128` by **`1.63x`** (`70.68 -> 115.16` tok/s) and `pp512` by **`1.45x`** (`10,610.67 -> 15,373.75` tok/s) while cutting peak VRAM by `3,998 MiB`.
- **Dense vs. MoE ceiling on 24 GB Blackwell mobile VRAM:** Dense `27B-33B` checkpoints (`17.4-18.8 GiB` active per token) sit cleanly at **`32.76-36.03` tok/s** without speculation (`~615-625 GiB/s` binary, or `~662-671 GB/s` decimal, effective read throughput across weight bytes). Sparse MoE architectures (`GPT-OSS-20B MXFP4` and `flint UD-Q3_K_XL`) exceed **`200` tok/s** because only a subset of experts executes per token.
- **Tight run-to-run variance:** Standard deviation across 3 repetitions on `tg128` stayed between `0.03` and `2.35` tok/s (`<0.1%` to `3.3%` CV), confirming thermal stability under `67-71 C` peak GPU temperatures.

---

## Stage 2: Controlled Causal Speculation & Context Sweep (`A..G`)

Every configuration ran on a fresh loopback `llama-server.exe` (`127.0.0.1`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -np 1 --jinja --no-cache-prompt --metrics`) against the exact three SHA-256-verified synthetic workloads in [prompts/TEST-PROMPTS.md](../prompts/TEST-PROMPTS.md) (`temperature=0.0`, `seed=42`, `max_tokens=512`, `cache_prompt=false`, 1 unmeasured warmup request before scoring).

### 2.1 Pooled Throughput & Telemetry Across All 7 Configurations

| Config | Model & Context | Requested Speculation | Pooled `pp` (tok/s) | Pooled `tg` (tok/s) | Draft Accept (`acc / gen`) | Peak VRAM (MiB) | Fallback? |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: |
| **A** | `Qwen3.8-27B` `8K` | `none` | 543.78 | **32.67** | N/A | 20,353 | No |
| **B** | `Qwen3.8-27B` `8K` | `draft-mtp`, `n_max=2` | 555.51 | **61.51** | `64.01%` (`859/1,342`) | 21,189 | No |
| **C** | `Qwen3.8-27B` `8K` | `draft-mtp`, `n_max=4` | 565.09 | **76.32** | `52.22%` (`1,034/1,980`) | 21,198 | No |
| **D** | `Qwen3.8-27B` `32K` | `none` | 618.73 | **32.71** | N/A | 21,270 | No |
| **E** | `Qwen3.8-27B` `32K` | `draft-mtp`, `n_max=2` | 567.46 | **61.48** | `64.01%` (`859/1,342`) | 22,200 | No |
| **F** | `Nemotron-3.5-Bolt` `8K` | `none` | 1,618.81 | **72.20** | N/A | 10,897 | No |
| **G** | `Nemotron-3.5-Bolt` `8K` | `draft-dflash`, `n_max=8`* | 1,537.03 | **208.18** | `42.95%` (`1,145/2,666`) | 11,485 | No (*clamped to 7) |

*\*Forensic note captured from Config G startup log:* `llama-server b13121` explicitly logged `requested draft size (n_max=8, n_min=0) exceeds the trained block size 8 -- clamping to 7` and initialized `draft-dflash` with `block_size=8, mask_token_id=4, n_extract=5` via device buffer. Because `runner.py` records startup logs and draft counters verbatim, this engine-side clamping is preserved transparently rather than hidden.

### 2.2 Exact Causal Ratios & Per-Workload Breakdown

| Causal Comparison | Pooled Baseline (tok/s) | Pooled Candidate (tok/s) | Pooled Ratio | Delta | Prose (`P1`) Ratio | Structured (`P2`) Ratio | Coding (`P3`) Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen 8K: MTP-2 vs OFF (`B / A`)** | 32.67 | 61.51 | **`1.8828x`** | `+88.28%` | `1.8857x` (`61.34`) | `1.7478x` (`57.14`) | `2.0367x` (`66.38`) |
| **Qwen 8K: MTP-4 vs OFF (`C / A`)** | 32.67 | 76.32 | **`2.3360x`** | `+133.60%` | `2.3140x` (`75.28`) | `2.2273x` (`72.82`) | `2.4804x` (`80.84`) |
| **Qwen 32K: MTP-2 vs OFF (`E / D`)** | 32.71 | 61.48 | **`1.8793x`** | `+87.93%` | `1.8808x` (`61.41`) | `1.7437x` (`56.93`) | `2.0359x` (`66.47`) |
| **Qwen MTP OFF: 32K vs 8K (`D / A`)** | 32.67 | 32.71 | **`1.0013x`** | `+0.13%` | `1.0037x` | `0.9987x` | `1.0016x` |
| **Qwen MTP-2: 32K vs 8K (`E / B`)** | 61.51 | 61.48 | **`0.9995x`** | `-0.05%` | `1.0012x` | `0.9963x` | `1.0013x` |
| **Nemotron 8K: DFlash ON vs OFF (`G / F`)** | 72.20 | 208.18 | **`2.8832x`** | `+188.32%` | `2.7730x` (`200.09`) | **`3.4020x` (`249.09`)** | `2.6009x` (`184.27`) |

*Timing numerator convention note:* Per-prompt `predicted_per_second` in `stage2_causal_speculation.json` is recorded verbatim from `llama-server`, which computes `(predicted_n - 1) / (predicted_ms / 1000)` (`511 / predicted_ms` at `max_tokens=512`), whereas `pooled_predicted_per_second` computes `total_predicted_n / (total_predicted_ms / 1000)` (`1536 / total_predicted_ms`). This produces a deterministic `+0.195%` (`512/511`) offset between pooled and per-prompt values (visible on Config D: `32.7134` pooled vs `32.6464-32.6529` per prompt). Because every matched Stage 2 arm generated `512` tokens per prompt, the `512/511` factor cancels out identically in all causal speedup ratios (`0.0000%` ratio distortion).

### Key Stage 2 Engineering Findings
- **MTP-4 beats MTP-2 despite lower per-token acceptance:** Moving `Qwen3.8-27B` from `MTP-2` (`64.01%` acceptance, mean accepted span `2.12-2.46`) to `MTP-4` (`52.22%` acceptance, mean accepted span `2.94-3.25`) boosted net committed decode speed by an additional **`+24.1%`** (`61.51 -> 76.32` tok/s) for only `+9 MiB` extra VRAM.
- **Exact deterministic reproducibility across `8K` and `32K`:** Under `temperature=0.0`, `seed=42`, `Qwen3.8-27B` produced the **exact same draft counts** (`286/448`, `270/479`, `303/415`, total `859/1,342`) and identical `reasoning_chars` (`2471`, `2440`, `2676`) at both `8K` (Config B) and `32K` (Config E), proving `32K` `q8_0` KV allocation (`22,200 MiB` peak VRAM) stayed 100% GPU-resident with zero decode penalty at short prompt fill.
- **Workload shape drives DFlash gain:** On `Nemotron-3.5-Bolt-E4B BF16`, block drafting accelerated structured JSON (`P2`) by **`3.402x`** (`249.09` tok/s, `55.49%` accept, mean span `4.78`), compared to `2.773x` (`200.09` tok/s) on prose and `2.601x` (`184.27` tok/s) on coding. Because `Nemotron` emitted visible JSON content within the 512-token cap (`597` content chars + `1,231` reasoning chars), whereas `Qwen3.8-27B` spent all `512` tokens inside its thinking trace (`content_chars=0`, `reasoning_chars=2,333-2,676`), `Qwen3.8-27B`'s `P2` arm did not yet enter repetitive JSON tokens and therefore showed no artificial JSON spike (`72.82` tok/s vs `80.84` tok/s on coding).
- **Important `b13121` CLI breaking change:** Older `llama.cpp` flags (`--draft-max`, `--spec-type mtp`) have been removed or renamed in `b13121`. Reproducible scripts MUST use `--spec-type draft-mtp` / `--spec-type draft-dflash` and `--spec-draft-n-max`.

---

## Stage 3: Speed vs. Verified Utility Quadrant (`tool-eval-bench --short`)

Four key VRAM-fit models were evaluated sequentially against fresh loopback `llama-server.exe` instances (`-c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja --metrics`) using `tool-eval-bench` (pinned commit `b081709d`, `--short` = 15 core scenarios across 5 categories, `--parallel 1`, `--seed 42`, `--timeout 180`). Server decode throughput was measured directly from `llama-server` Prometheus `/metrics` (`llamacpp:tokens_predicted_total / llamacpp:tokens_predicted_seconds_total`) across the entire 15-scenario session.

| Model ID | Avg Decode (`tok/s`) | Full Pass (`15`) | Partial | Hard Fail | Points (`30`) | Final Score | Deployability / Resp. | Wall Time (s) | Non-Pass Scenarios |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **`Qwen3.8-27B-Q5_K_P`** | 32.52 | **`15 / 15` (`100.0%`)** | 0 | **0** | **30 / 30** | **`100.0`** | `85 / 49` | 145.38 | None |
| **`Nemotron-3.5-Bolt-E4B-BF16`** | 73.17 | `12 / 15` (`80.0%`) | 3 | **0** | 27 / 30 | **`90.0`** | `79 / 54` | 108.94 | Partial: `TC-03`, `TC-11`, `TC-14` |
| **`Gemma-4-E4B-Q8_K_P`** | 109.66 | `11 / 15` (`73.3%`) | 2 | **2** | 24 / 30 | **`80.0`** | `74 / 59` | 84.72 | Fail: `TC-10`, `TC-12`; Partial: `TC-03`, `TC-11` |
| **`GPT-OSS-20B-MXFP4`** | **196.45** | `11 / 15` (`73.3%`) | 2 | **2** | 24 / 30 | **`80.0`** | `85 / 96` | **43.04** | Fail: `TC-05`, `TC-12`; Partial: `TC-14`, `TC-15` |

### Failure-Mode Diagnosis (Why `196 tok/s` Lost to `32.5 tok/s`)

Mapping non-pass IDs to the official `tool-eval-bench --short` rubric exposes concrete operational risks hidden by raw `tok/s` leaderboards:

1. **`TC-12 (Impossible Request)` - The Restraint Trap:** Both fast 80-point models (`GPT-OSS-20B-MXFP4` and `Gemma-4-E4B-Q8_K_P`) suffered hard failures on `TC-12`. Worse, `GPT-OSS-20B` burned **`25.40 s`** on `TC-12` alone (**`59.0%` of its entire 15-scenario wall time of `43.04 s`**), looping instead of recognizing an impossible request.
2. **`TC-05 (Date and Time Parsing)` & `TC-14/TC-15` (Error Recovery):** `GPT-OSS-20B` failed parameter precision (`TC-05`) and degraded to partial credit on `TC-14 (Malformed Response)` and `TC-15 (Conflicting Information)`. In production agents, silent parameter errors and mishandled malformed tool payloads trigger cascading downstream retries.
3. **`TC-10 (Trivial Knowledge)` & `TC-11 (Simple Math)`:** `Gemma-4-E4B` over-called tools on trivial questions (hard fail `TC-10`, partial `TC-11`) while missing implicit tool need (`TC-03` partial). `Nemotron-3.5-Bolt-E4B` avoided all hard failures (`0` fails, `90.0` score), losing only partial credit on `TC-03`, `TC-11`, and `TC-14`.
4. **The Workstation Sweet Spot:** On a 24 GB RTX 5090 Laptop, `Qwen3.8-27B Q5_K_P` was the **only** model to achieve `100.0` (`15/15`, zero hard fails, zero partials). Combining `Qwen3.8-27B`'s verified tool reliability with Stage 2's **`MTP-4` (`76.32 tok/s`, `2.34x`)** or **`32K MTP-2` (`61.48 tok/s`, `1.88x`)** preserves exact target-model token distribution while more than doubling responsiveness.

---

## How to Audit 700 tok/s Community Claims

Local LLM forums frequently circulate headlines of `600` to `1,700+ tok/s` on RTX 5090 hardware. Every external figure below is **SOURCE-REPORTED (NOT LOCALLY EXECUTED)**: none of `Basalt`, `Qwen4-35B-A3B-NVFP4`, `qwen4_fast`, `Strata`, or `qvb8` were installed or executed in this study. Comparing those source-reported figures against our locally verified `b13121` data shows how to audit high-speed claims without falling for apples-to-oranges traps:

| External System / Report | Evidence Status | Source-Reported Speed | Hardware / Weights / Workload Caveat |
| :--- | :--- | ---: | :--- |
| `Basalt` + `Qwen4-35B-A3B-NVFP4` + DFlash 2 (Ryzen 9955HX3D) | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `687` tok/s (structured); `289.1` conv; `250.6` prose | RTX 5090 Laptop 24 GB (`200 W` reported), sparse `3B`-active MoE, calibrated `NVFP4`, sparse lookup table in host RAM, structured-output peak only |
| `Basalt` + `Qwen4-35B-A3B-NVFP4` + DFlash 2 (Intel 275HX) | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `637` tok/s (structured); `268.4` conv; `234.8` prose | Closer Intel mobile CPU (`175 W` reported); structured JSON is `2.71x` faster than prose on the exact same machine |
| `Basalt` Windows 72-config matrix (RTX 5090 Laptop 24 GB) | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `440.9` engine median / `374.4` wall (1-req); `829.5` (8-req) | `829.5` tok/s is **8-request aggregate throughput** (`153.45` per-request median), NOT single-stream chat latency |
| `Strata 0.2.29` vs `llama.cpp b12973` (`Qwen4 UD-IQ4_XS`) | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `258.7-265.0` (Strata) vs `133.4-157.3` (`llama.cpp`) | Same GGUF weight comparison; demonstrates engine-level delta separate from weight/pack format |
| `qwen4_fast` FP4 route (Desktop RTX 5090 32 GB, 400 W) | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `1,480` avg / `1,714` peak (`1,447.3` edit prompt) | Reports `26.5 GiB` idle VRAM (does **not** fit a 24 GB laptop GPU unchanged); uses text-reuse verification for edits and discloses token-cap loop failures on coding evals |
| `qvb8` on NVIDIA GB10 class hardware | **SOURCE-REPORTED (NOT LOCALLY EXECUTED)** | `12-19` tok/s | Separate lower-bandwidth hardware class; illustrates why memory bandwidth dominates unspeculated dense decode |

### Five Audit Questions for Any Community Speed Claim
1. **Single-stream committed decode vs. aggregate or prefill?** In our own Stage 1 data, `Gemma-4-E4B` hits `15,374 tok/s` on `pp512` prefill (`133x` higher than its `115.2 tok/s` decode). Never confuse prefill or 8-stream aggregate throughput with single-user response speed.
2. **Active parameters and quantization parity?** A `3B`-active `NVFP4` MoE model reads a fraction of the bytes per token of a `27.3B` dense `Q5_K_P` model.
3. **Structured JSON vs. prose/coding workload shape?** Our own Stage 2 DFlash data proves structured JSON (`249.09 tok/s`, `3.40x`) runs `35%` faster than coding (`184.27 tok/s`, `2.60x`) on the exact same model and server.
4. **Desktop 32 GB (400-575 W) vs. Laptop 24 GB (150-175 W)?** VRAM capacity (`23.89 GiB` / `24,463 MiB` total, `~22.61 GiB` / `23,151 MiB` free on Windows WDDM) and mobile power limits are hard physical walls.
5. **Where is the independent tool/task reliability score?** A `196 tok/s` model that fails `TC-05` and loops `25.4 s` on `TC-12` is slower in **verified completed tasks per hour** than a `61-76 tok/s` `MTP` model that passes `15/15`.

---

## Honest Limitations & Non-Claims

1. **Single laptop hardware sample:** All measurements reflect one MSI Titan 18 HX AI A2XWJG (`RTX 5090 Laptop GPU`, `Driver 610.74`, Windows 11 Pro WDDM). Results do not generalize linearly to desktop RTX 5090 32 GB cards, Linux headless setups, or different chassis power limits.
2. **Stage 2 context allocation vs. filled long context:** Configs D and E tested `-c 32768` KV allocation with short prompts (`142-247` prompt tokens) and bounded `max_tokens=512`. They prove `32K` allocation does not cause VRAM spill or decode slowdown on short turns; they do **not** measure attention bandwidth degradation at `28K-32K` filled KV occupancy.
3. **Bounded `max_tokens=512` and thinking channels:** Under `max_tokens=512`, `Qwen3.8-27B` spent all 512 tokens inside `reasoning_content` (`finish_reason="length"`). Stage 2 measures controlled token-generation rate and draft acceptance, not end-to-end prose completion quality (which requires uncapped multi-turn evaluation).
4. **Stage 3 suite scope (`--short`, single seed, baseline decode):** Stage 3 ran the 15-scenario `--short` suite at `seed=42` (`1` trial per scenario) without speculative decoding enabled during the tool-eval server run. While `--short` cleanly separated `100.0` vs `90.0` vs `80.0` deterministically across repeated runs, it does not replace `--hardmode`, multi-seed confidence intervals, or multi-hour coding-factory evaluations.
5. **No `700 tok/s` local pass claimed:** The highest locally measured single-stream decode rate in this study was `249.09 tok/s` (`Nemotron-3.5-Bolt-E4B BF16 + DFlash` on `P2` structured prompt) and `214.77 tok/s` (`GPT-OSS-20B MXFP4` in `llama-bench`). The `700 tok/s` single-stream target remains unachieved on this local `llama.cpp` stack.
6. **External engines unexecuted:** All `Basalt`, `Qwen4-35B-A3B-NVFP4`, `qwen4_fast`, `Strata`, and `qvb8` figures in the audit section are explicitly source-reported and were not locally downloaded, installed, or executed.
