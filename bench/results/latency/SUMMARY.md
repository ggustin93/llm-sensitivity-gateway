# Benchmark latency/memory, Apple M1 16 GB (27/10/2026)

Summary from the benchmark agent; raw per-call data in the JSON files of this folder. Batch 1, tokenization included, 20 French strings (half 33-44 tokens, half 137-264), 100 warm calls + 300 sustained.

| Setup | p50 ms | p95 ms | p50 short / long | Peak RSS MB | Disk MB |
|---|---|---|---|---|---|
| e5-small PyTorch CPU fp32 | 27.0 | 57.5 | 17 / 54 | 780 | 471 |
| e5-small ONNX int8 + HF tokenizers | 12.0 | 51.4 | 5.8 / 46 | 737 | 118 |
| e5-small ONNX int8 + sentencepiece | 9.8 | 36.5 | 5.0 / 34 | 401 | 118 (+5) |
| e5-base ONNX int8 + sentencepiece (added later, rerun) | 23.9 | 69.1 | 10.5 / 67 | 795 | 278 |
| e5-small ONNX fp32 | 45.6 | 117.5 | 14 / 93 | 1589 | 470 |
| Qwen3-0.6B torch CPU, 1 forward | 359 | 860 | 253 / 606 | 2517 | 1503 |
| Qwen3-0.6B torch MPS fp16 | 186 | 323 | 112 / 315 | 2775 | 1503 |
| Qwen3-0.6B mlx-lm bf16 | 124 | 276 | 87 / 262 | 867 (MLX peak 1514) | 1503 |

Verdict on spec estimates:
- "~5-15 ms": holds for short prompts and overall p50; NOT for ~260 tokens (34-46 ms). Plan ~15 ms + 0.12 ms/token, or cap input ~128 tokens.
- "~300 MB": NOT with HF tokenizer.json (+~405 MB, 250k vocab) -> ~737 MB peak; ~400 MB with the 5 MB sentencepiece.bpe.model (ids identical except a trailing-whitespace token; strip input).
- int8 vs fp32 embeddings: cosine min 0.983 / mean 0.988 -> fine, but train heads on int8 embeddings.
- "MPS slower than CPU": false for Qwen (MPS ~2x faster), memory 2.8 GB peak.
- Thermal: e5 and Qwen CPU/MPS flat over 300 calls; MLX p95 drifted 272 -> 382 ms (not proven throttling).
- ONNX export needed a wrapper module (transformers 5.21, legacy exporter dynamo=False, opset 17, quantize_dynamic QInt8).

Suggested spec edits: "~5 ms short / ~35-45 ms at 260 tokens"; "~400 MB with sentencepiece, ~740 MB with tokenizer.json".

Later the same day (repo `bench/`):
- e5-small int8 + sentencepiece rerun: p50 11.3 ms, p95 36.5 ms, short/long 5.4 / 32 ms, peak RSS 438 MB (first run: 401 MB). Background load differs between runs; quote ~400-450 MB.
- e5-base int8 + sentencepiece: the first run reported 1870 MB peak RSS because the same process first downloaded the model; discarded. Rerun: 795 MB. A bare ONNX Runtime session check (no tokenizer, 262 tokens) gives ~360 MB (small) and ~720 MB (base); disabling the memory arena or graph optimisations changes nothing.
