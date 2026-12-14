# Engineering Journal 01: Persisted Settings Are Not Loaded Settings

**Five Silent Failure Modes in Local LLM Serving (Forensic Diagnostics)**

- **Author:** Galen Coulter-Ledbetter
- **Diagnostic Window:** October 30 - November 23, 2026 (`llama.cpp b11980` through `b12631`, commit `8ce00e057`, Unsloth Studio Windows desktop stack), plus standalone CLI backend check on December 14, 2026 (`llama.cpp b13121`, commit `274bb18ba`).
- **Scope Separation:** All November 2026 throughput observations cited in this journal are **historical operational diagnostics** captured during incident debugging on older builds (`b11980`..`b12631`). They are intentionally separated from the controlled, matched-prompt December 14, 2026 (`b13121`) causal benchmark study in [JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md](JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md).
- **Authorship & Review Disclosure:** Forensic diagnostics, code inspections, and engine logs were collected by the author; journal prose and harness code were synthesized and refined with AI assistance under direct author supervision. This document has **not** undergone independent external human peer review.

---

## Executive Summary

When local LLM throughput suddenly drops from 70 tok/s to 27 tok/s, or when a model emits raw `<tool_call>` text instead of executing tools, the natural instinct is to blame quantization, thermal throttling, or model weights. Across a month of production local serving forensics on an RTX 5090 Laptop GPU (24 GB VRAM), the dominant root causes were neither hardware defects nor bad weights. They were **silent control-plane divergences** where the persisted configuration, the UI display, and the live inference engine disagreed without raising an error.

This journal documents five concrete silent serving failure modes observed and verified against installed serving code and engine logs, alongside the defensive preflight checks built into this repository's runner (`src/rtx5090_benchmarks/runner.py`) and verifier (`src/rtx5090_benchmarks/verifier.py`).

| # | Failure Mode | Observed Symptom | Underlying Silent Divergence | Required Preflight Check |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Persisted override ignored by loader | Dense 27B stayed at `26.82-28.91` tok/s after saving `8K/MTP-4` override | `use_saved_settings=false` default + empty-variant local UI key shadowing | Inspect live `/props` and engine startup log; never trust DB/UI save receipts alone |
| 2 | Requested vs. effective speculation masking | Status reported `speculative_type=mtp` despite fallback or disabled drafting | Public status echoed requested mode; `spec_drafter_kind` survived fallback | Require empty fallback reason + exact draft depth + non-zero `draft_n` counters |
| 3 | Thread-scoped tool permission shadowing | Verification chat executed tools; continued thread emitted raw `<tool_call>` prose | Saved thread snapshot (`toolsEnabled=false`) overrode global defaults | Audit thread snapshot and global defaults separately; require structured tool trace |
| 4 | Misleading layer-offload counts under spill | `49/49` layers reported offloaded while MoE decode sat at `31.57` tok/s | `54,845 MiB` projected demand vs. `23,151 MiB` free VRAM overflowed `38` layers to host | Verify projected vs. free VRAM, host buffer allocations, and `nvidia-smi` telemetry |
| 5 | Unmarked route / missing CUDA DLL silent fallback | Standalone `llama-bench` saw `(none)` GPU devices; unmarked proxy stripped tools | Missing `cudart64_13.dll` / `cublas64_13.dll` on `PATH` fell back to CPU; utility proxy remapped model | Assert `CUDA0` via `--list-devices`, bind `127.0.0.1` only, disable redirects (`NoRedirect`) |

---

## Failure Mode 1: Persisted Server Overrides Ignored by Live UI Loader

### Observed Incident (November 22-23, 2026, `llama.cpp b12631`)
A per-model server-side override for `Qwen3.8-27B Q5_K_P` (`18.830 GiB`, embedded `nextn_predict_layers=1` MTP head) was verified in persisted Studio storage with `max_seq_length=8192`, `kv_cache_dtype=q8_0`, `n_batch=512`, `n_ubatch=128`, `speculative_type=mtp`, `spec_draft_n_max=4`, and `reasoning_budget=1024`.

Immediately afterward, a live chat run on the same checkpoint decoded `17,209` tokens in `641.59 s` (`26.82` tok/s, with adjacent runs at `28.22-28.91` tok/s). Without inspecting the engine log, that result could easily have been misreported as "MTP-4 gives zero speedup on Qwen3.8-27B."

### Root Cause
Inspecting the live `llama-server` startup log proved the engine had actually loaded `context=32768`, `batch=1024`, `ubatch=256`, and **no speculative implementation**. Code inspection of the serving control plane isolated three compounding mechanisms:

1. **Opt-in saved-settings merge:** `LoadRequest.use_saved_settings` defaulted to `false` (`backend/models/inference.py`), so `/api/inference/load` bypassed `_with_saved_settings` unless explicitly opted in.
2. **Caller-field precedence:** Even when `_with_saved_settings` ran (`backend/routes/inference.py`), it filled only unset fields. Because the desktop frontend (`chat-adapter`) constructed an explicit full payload from browser-cached UI state, explicit client fields superseded server-side saved overrides.
3. **Empty-variant key shadowing for local `.gguf` paths:** Browser config lookup (`unsloth_model_configs`) resolved absolute `.gguf` file paths by checking an **empty-variant** key first and consulting the quant-specific key only if the empty-variant entry was absent. Updating a quant-scoped override therefore left an older empty-variant entry silently winning on every subsequent load.

### Engineering Lesson
A database write or HTTP `200` from a settings endpoint proves **storage persistence only**, never **active inference state**. When comparing two inference configurations, the only valid manipulation check is the live engine's post-load startup log and runtime properties endpoint.

---

## Failure Mode 2: Requested vs. Effective Speculation Masking

### Observed Incidents (October 30 - November 23, 2026, `b11985`..`b12631`)
Speculative decoding introduces a subtle observability gap because a serving wrapper can accept a speculative flag, hit a VRAM or compatibility error at load or runtime, silently disable the drafter, and keep serving requests at `HTTP 200`:

- **Historical regression on `b11985` (`Qwen3.8-Flash-Next`):** Baseline decode measured `38.1` tok/s, MTP alone measured `51.4` tok/s (`88.6%-100%` acceptance), and expert caching alone measured `58.4` tok/s (with slower prefill). Combining both crashed on the first request and triggered a silent reload without MTP.
- **Status-field masking on `b12631`:** The public inference status payload mapped `speculative_type` to `requested_spec_mode` rather than effective runtime mode, while `spec_drafter_kind` remained populated even after fallback. Separate diagnostics also observed requested draft depths silently clamped (for example, depth `6` clamped to `5`) and GGUF custom draft paths silently dropped (`spec_draft_model` was MLX-only in the auto-switch mapper).

### Engineering Lesson
A status check that inspects only `"speculative_type": "mtp"` will return a false positive during silent fallback. Effective speculation must be verified through a conjunction of independent signals:

1. Requested mode matches the engine's exact CLI vocabulary (note: on `llama.cpp b13121`, `--draft-max` has been removed in favor of `--spec-draft-n-max`, and `--spec-type` requires `draft-mtp` or `draft-dflash`, not bare `mtp`).
2. Startup logs show zero fallback/incompatibility lines and confirm draft initialization.
3. Per-request response timings (or Prometheus `/metrics` deltas) expose actual `draft_n` and `draft_n_accepted` counts. If drafting fails to start or silently degrades, the run must be logged honestly as an error or fallback, never folded into candidate averages.

---

## Failure Mode 3: Thread-Scoped Tool-Permission Shadowing

### Observed Incident (November 23, 2026, `Qwen3.8-27B Q5_K_P`, `8K/MTP-4`)
Once the native UI load state was reconciled to `8K/MTP-4`, a fresh verification thread achieved `69.85` tok/s (`364` tokens, `71.28%` draft acceptance, `14.621 s`) and executed a real web-search tool call returning verified hardware facts.

When operational work continued across turns (`58.86`, `50.00`, `50.81`, `47.98`, `47.92` tok/s) and revisited prior threads, the model suddenly stopped invoking tools, emitted raw `<tool_call>` tags as plain assistant text, claimed tool actions had occurred when zero tool executions existed, and hit the `8,192`-token context wall.

### Root Cause
Tool capabilities and model-load settings persisted in completely separate scopes:

- **Active thread snapshot vs. global defaults:** Toggling tool permissions while a thread is open writes a thread-scoped snapshot (`ChatThreadSettings`), leaving global next-chat defaults unchanged. Conversely, returning to an older thread restores its saved snapshot (`toolsEnabled=false`, `codeToolsEnabled=false`, `webFetchToolsEnabled=false`) even after global defaults were enabled.
- **Asymmetric field scopes:** Some controls (such as automatic post-answer `searchImages`) lived only in global settings, whereas explicit `toolsEnabled` and `imageToolsEnabled` lived in per-thread snapshots.
- **Confounded speed comparison:** Comparing the earlier `26.82` tok/s run (`32K`, `1024/256`, `17,209` tokens, MTP off) directly against the `69.85` tok/s run (`8K`, `512/128`, `364` tokens, MTP-4 on) confounded four variables at once (context length, batch/ubatch, output length, and speculation).

### Engineering Lesson
Never infer tool readiness from prose claims or from a different chat thread's pass. Separate throughput benchmarking from tool-use qualification, and evaluate tool execution through a deterministic, multi-scenario harness (`tool-eval-bench`) over a verified `--jinja` OpenAI-compatible route.

---

## Failure Mode 4: Misleading Layer-Offload Counts Under VRAM Oversubscription

### Observed Incident (November 23, 2026, `Qwen3.8-Flash-Next UD-IQ3_XXS`, `b12631`)
A `76.333 GiB` 3-shard MoE checkpoint ran on the 24 GB VRAM laptop GPU at `31.57` tok/s generation (`554.87` tok/s prompt evaluation; `53.53%` MTP depth-2 acceptance on `7,619/14,232` drafted tokens). Naive inspection of offload summaries showed `49` offloaded layers, which can mislead readers into assuming full GPU residency.

### Root Cause
Engine fit logs projected `54,845 MiB` of device memory demand against `23,151 MiB` free VRAM, overflowing `38` layers/buffers into CPU and `CUDA_Host` memory (`15,089.50 MiB` CUDA buffer alongside substantial host buffers). A parallel effect appeared on dense `Qwen3.8-27B Q5_K_P` at extreme fill: once conversation context grew to `60,877` tokens, KV/host spill collapsed decode from `~28` tok/s down to `11.52` tok/s (`101.4` tok/s prefill).

### Engineering Lesson
Offloaded layer counts do not prove full VRAM residency when MoE expert tensors or oversized KV caches spill into host RAM. Every benchmark receipt should pair weight size (GiB) with observed `nvidia-smi` idle, loaded, and peak VRAM (MiB) plus context size and KV cache quantization (`q8_0`).

---

## Failure Mode 5: Unmarked Route Remapping and Standalone CUDA DLL Silent CPU Fallback

### Observed Incidents (November 14-22, 2026 & December 14, 2026)
Two related boundary failures show how easily benchmark harnesses can measure the wrong execution path without throwing an exception:

1. **Proxy route remapping (internal diagnostic ticket `LT-114`, November 2026):** Sending an unmarked tool-eval request through a local multi-agent middleware port routed traffic to a utility handler that stripped tool schemas and silently mapped unrecognized model names to a default writer model.
2. **Standalone `llama.cpp` CUDA DLL resolution (`b13121`, December 14, 2026):** On Windows installations where Unsloth Studio compiles `llama.cpp` against CUDA 13.x and bundles `cudart64_13.dll`, `cublas64_13.dll`, and `cublasLt64_13.dll` inside its virtual environment (`torch/lib`) rather than system `PATH`, invoking `llama-bench.exe` or `llama-server.exe` directly from a clean shell silently failed to load `ggml-cuda.dll`. Running `llama-bench.exe --list-devices` returned `Available devices: (none)` and loaded only `ggml-rpc.dll` and `ggml-cpu-alderlake.dll` with zero fatal CUDA error. Prepending the CUDA runtime DLL directory immediately restored `CUDA0: NVIDIA GeForce RTX 5090 Laptop GPU (24462 MiB, 23151 MiB free), compute capability 12.0`.

### Engineering Lesson
Treat execution-backend verification as a hard preflight gate, not an assumption:

- Assert `CUDA0` is present in `llama-bench --list-devices` before starting any GPU benchmark.
- Launch `llama-server` strictly on loopback `127.0.0.1` with an explicit `-a <model_id>` alias, `--metrics`, and `NoRedirect` HTTP client handling.
- Enforce single-model GPU residency and verify `nvidia-smi` memory returns below `3,000 MiB` between configurations so prior VRAM allocations never contaminate the next arm.

---

## Summary: Control-Plane Invariants Enforced in `JOURNAL-02`

Every controlled measurement in [JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md](JOURNAL-02_Speed-vs-Verified-Utility-RTX5090-b13121.md) directly applies the five defenses derived above:

1. **Direct loopback serving (`127.0.0.1`)** bypassing desktop UI caches and proxy remapping.
2. **Explicit CUDA backend preflight** (`CUDA0` verified via `--list-devices`) and per-run `nvidia-smi` idle/peak VRAM guards (`< 3,000 MiB` idle between every run).
3. **Matched parameters across every causal pair** (identical prompts verified by SHA-256, `temperature=0.0`, `seed=42`, `max_tokens=512`, `cache_prompt=false`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `-b 512 -ub 128`, `-np 1`).
4. **Honest error & fallback recording** with startup log parsing and exact `draft_n` / `draft_n_accepted` capture.
5. **Independent tool-reliability evaluation** (`tool-eval-bench --short`, pinned commit `b081709d`, seed `42`) decoupled from synthetic token speed.
