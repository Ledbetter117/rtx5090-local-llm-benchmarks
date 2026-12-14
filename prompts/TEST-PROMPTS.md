# Controlled Local LLM Benchmark Prompts - Identical Workloads Across Profiles

Use a fresh single-turn request or fresh chat for each prompt and keep sampling (`temperature=0.0`, `seed=42`, bounded `max_tokens`), context size, KV cache quantization, batch sizes, and tool access matched across compared profiles. Do not compare a warm long-chat baseline against a fresh candidate. Preserve every attempt, including unsupported flags, fallbacks, errors, and early stops. Run the short-context comparison at 8K, then repeat at 32K; an 8K result does not qualify 32K behavior.

These are synthetic generation and reasoning checks with zero private or personal data. The repetitive structured JSON arm is deliberately favorable to speculative drafting and must not represent general prose or coding throughput. No prompt can configure the inference engine or guarantee its speed.

## 1. Prose / research-planning workload

Write a practical 1,400-1,800-word investigation plan for improving a local AI assistant used by a solo software engineer. Use only the facts below; do not browse, execute tools, or invent measurements. The workstation has one 24 GB laptop GPU and ample host RAM. It must handle ordinary conversation, reading source documents, writing code, handling a failed tool call, pausing and resuming. Two candidate configurations use the same model: A has speculation off; B has speculation enabled. No measured speed or quality results exist yet. Explain how to compare them fairly, separate prompt processing from generation and tool time, detect silent fallback, keep accepted work per hour visible, evaluate changes of context length, and preserve failures. Give a concrete measurement table and recovery procedure. Include a section distinguishing facts, assumptions and proposed tests. Do not claim that either candidate is faster or ready for production. Finish with five measurable decisions the results would support.

## 2. Structured generation workload

Produce a JSON array containing exactly 100 objects. Object n has id n, project "qwen-calibration", profile "candidate", context_tokens 8192, and a unique useful sentence in the field observation_question about measuring local AI performance or task reliability. IDs run from 1 to 100. Do not use Markdown fences or tools. Do not invent a measured performance result. Return only the JSON array.

## 3. Coding / problem-solving workload

Write a complete standard-library Python module and separate unittest suite for normalizing synthetic shift availability. An input record has id, date in ISO YYYY-MM-DD format, mark, and note. Trim and uppercase mark: A means AVAILABLE; U means UNAVAILABLE; N means NIGHT. Unknown or blank marks require REVIEW. Invalid dates require INVALID. Preserve the note as inert text; never execute it. Exact repeated records are duplicates and produce one result; the same id with different payloads produces INVALID. Do not infer a person's intent or correct a date silently. Input order must not change the result. Explain the design, give runnable code and meaningful tests, including a malicious-looking note, an impossible Gregorian date, conflicting IDs, and reversed inputs. You have no file-execution tools in this prompt: label code as proposed and tests as not run.

## 4. Natural follow-up and correction (interactive protocol reference)

After prompt 3 in an interactive multi-turn session: "Correction: N means REVIEW until a shift start time is supplied. Update the proposed module and affected tests. Preserve the other rules. Tell me precisely what changed and whether any tests were actually executed."

Then ask: "Give me status only; do not change or run anything."

A real tool-execution check requires a tool-enabled harness such as `tool-eval-bench`; the no-tools prompts above cannot prove tool execution reliability.

## Record for each attempt

Record profile, actual model/quant, context, engine build, effective speculation/fallback, prompt token count, output token count, prompt-evaluation speed, generation speed, wall time, stop reason, and any exposed draft-acceptance counters (`draft_n`, `draft_n_accepted`). Missing counters stay explicitly `null`/unknown. Record GPU memory and temperature telemetry only when directly observed.

Compute pooled generation rate as total generated tokens divided by total generation seconds for the same workload/profile. Do not average unlike peaks, count rejected drafts, count input tokens, or label concurrent totals as single-response speed. Report individual results and failures alongside any summary.

**700 tok/s acceptance criterion:** at least 700 committed generated tokens/s over a declared completed single-response generation interval, with its quality result and context disclosed. It is a workload-specific result. A brief displayed peak, output truncated mid-task, or an aggregate across concurrent requests does not satisfy a sustained single-response claim.

## Prompt SHA-256 Manifest

Exact UTF-8 SHA-256 hashes of the three canonical Stage 2 prompt bodies parsed from sections 1-3 above and verified deterministically against `results/stage2_causal_speculation.json`:

| Prompt ID | Section | Length (chars) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `prompt_1_prose` | 1. Prose / research-planning workload | 1018 | `fa11fb8e2e516850f5cc3c2ccc17d1ebf3a401f094f53aed294dfc6b60c61af3` |
| `prompt_2_structured` | 2. Structured generation workload | 395 | `195af3e6431fa820c0188313d0499d6815add4f3504f45a479c50f8bb845cf9b` |
| `prompt_3_coding` | 3. Coding / problem-solving workload | 867 | `54bcb3b9a24d3c5900c13818de7c91ae9f5777e438b33c21a35d6361f5b1ecdf` |
