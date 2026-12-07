# PRD: vLLM.go — Self-Contained Educational Model Serving Engine in Go

> **GitHub Tracking Issue:** [#1](https://github.com/Ravicha2/vLLM.go/issues/1)

## Problem Statement

A learner who is new to both the Go programming language and LLM model serving wants to understand how modern inference engines (specifically vLLM) work under the hood while simultaneously building practical fluency in Go. Production serving stacks like vLLM or TensorRT-LLM are massive, GPU-bound, multi-language codebases (Python + C++ + CUDA) that obscure core serving ideas—continuous batching, paged KV caches, preemption, prefix caching, and streaming request lifecycles—behind hardware kernels and distributed orchestration. Existing beginner Go tutorials, meanwhile, rarely cover stateful concurrency, memory pools, and streaming network services together.

## Solution

Build **vLLM.go**, a self-contained, zero-CGO, pure-Go educational model serving engine inspired by vLLM. The engine implements the real serving control plane—OpenAI-compatible HTTP/SSE endpoints, tokenization, sampling, an iteration-level continuous-batching scheduler, a PagedAttention-style block manager for KV cache memory, memory-pressure preemption, chunked prefill, automatic prefix caching, and live serving metrics—backed by a pluggable model runner interface.

To stay completely self-contained and runnable on any laptop without a GPU, the project starts with a deterministic pure-Go toy autoregressive runner that allocates and writes real KV-cache tensors into the paged block pool and simulates configurable prefill/decode latency. An optional stretch milestone swaps in a tiny pure-Go float32 Transformer runner (no external runtime or CGO) to prove the serving stack works unchanged with real neural network weights.

## User Stories

1. As a learner new to Go, I want a minimal, runnable HTTP server with clean project structure and a health check, so that I can verify my Go toolchain and learn `net/http` fundamentals immediately.
2. As a learner, I want to send a completion request with a prompt to an OpenAI-compatible endpoint and receive a JSON response, so that I understand the standard LLM serving API contract.
3. As a learner, I want the server to shut down gracefully on interrupt signals, so that I learn idiomatic Go lifecycle management and `context.Context`.
4. As a learner, I want prompts to be converted into integer token IDs and decoded back into text through a simple tokenizer interface, so that I understand why inference engines operate on token IDs rather than raw strings.
5. As a learner, I want every incoming request represented as a Sequence with an explicit lifecycle state (`Waiting`, `Running`, `Preempted`, `Finished`) and finish reason (`length`, `stop`, `abort`), so that I can trace how a request moves through the serving engine.
6. As a learner, I want a deterministic toy autoregressive model runner with configurable prefill and decode step latencies, so that I can experiment with serving mechanics without downloading multi-gigabyte weights or needing a GPU.
7. As a learner, I want to configure sampling parameters (`temperature`, `top_k`, `top_p`, `seed`, `max_tokens`, and `stop` sequences), so that I understand how raw model logits become the next token.
8. As a learner, I want greedy decoding (`temperature = 0`) and seeded sampling to produce reproducible outputs, so that I can write reliable tests and debug generation step by step.
9. As a learner, I want to pass `"stream": true` on completion requests and receive tokens one by one via Server-Sent Events (`data: {...}` ending in `data: [DONE]`), so that I learn how low-latency token streaming works in HTTP and Go.
10. As a learner, I want the serving engine to run generation asynchronously in its own loop and deliver tokens over Go channels, so that I practice goroutines, channels, and `select` on a real problem.
11. As a learner, I want client disconnects or request timeouts to immediately cancel in-flight generation and release resources, so that abandoned HTTP requests do not waste compute or memory.
12. As a learner, I want multiple concurrent requests to be scheduled together at every single decode iteration (continuous batching), so that short requests finish immediately instead of waiting behind long requests.
13. As a learner, I want to configure batching limits such as maximum concurrent sequences and maximum batched tokens per step, so that I can observe the throughput-versus-latency tradeoff firsthand.
14. As a learner, I want incoming requests that exceed current capacity to wait in a FIFO queue and automatically enter the running batch as soon as a slot frees up, so that the server handles bursts gracefully without dropping traffic.
15. As a learner, I want the KV cache to be partitioned into fixed-size physical blocks managed by a block pool, so that I understand how PagedAttention eliminates contiguous memory fragmentation.
16. As a learner, I want each sequence to maintain a logical-to-physical block table that grows on demand as tokens are generated, so that memory is allocated only as needed rather than reserved up front for maximum sequence length.
17. As a learner, I want the toy model runner to read and write real float32 K/V values into the allocated physical blocks using the block table, so that paged memory indexing is concrete rather than purely symbolic.
18. As a learner, I want all physical blocks owned by a sequence to be freed immediately when the sequence finishes or is aborted, so that memory leaks are prevented and verified by tests.
19. As a learner, I want the scheduler to consult the KV block manager before admitting a waiting request or advancing a running decode step, so that the engine never allocates beyond its configured block budget.
20. As a learner, I want the engine to preempt the most recently admitted running sequence (freeing its blocks and returning it to the waiting queue for recomputation) when the KV cache runs out of free blocks mid-generation, so that active decode batches never deadlock under memory pressure.
21. As a learner, I want long prompts to be split across multiple scheduler iterations (chunked prefill) according to a per-step token budget, so that a single large prompt does not stall token streaming for concurrent decode requests.
22. As a learner, I want full KV blocks to be content-hashed (chained with their parent block hash) and cached for reuse across requests, so that repeated prefixes like shared system prompts skip redundant prefill computation.
23. As a learner, I want shared prefix blocks to use reference counting and copy-on-write safety (only immutable full blocks are shared), so that multiple sequences can safely share physical memory without corrupting each other.
24. As a learner, I want unreferenced cached prefix blocks to be evicted in LRU order when free blocks are needed for new allocations, so that prefix caching never reduces effective KV capacity.
25. As a learner, I want an OpenAI-compatible chat completions endpoint that formats role-based messages (`system`, `user`, `assistant`) and supports both non-streaming and SSE streaming responses, so that I can test the server with standard OpenAI-style payloads.
26. As a learner, I want a metrics endpoint reporting TTFT (Time To First Token), TPOT (Time Per Output Token), token throughput, waiting/running queue depths, KV cache block utilization percentage, and prefix cache hit rate, so that I can quantitatively see how serving optimizations behave.
27. As a learner, I want a concurrent CLI load generator written in Go that fires configurable batches of requests (including shared-prefix workloads) and prints latency percentiles and throughput summaries, so that I can experiment with batching, preemption, and prefix caching live.
28. As a learner, I want an optional pure-Go tiny Transformer model runner that plugs into the exact same runner interface and reads directly from the paged KV cache, so that I can verify the entire serving engine generates real English text with zero changes to the scheduler or HTTP layer.
29. As a learner, I want step-by-step walkthrough documentation for every issue and a visual architecture diagram, so that I understand both the Go idioms and the serving concepts before writing code.

## Implementation Decisions

### Deep Modules & Responsibilities

1. **Tokenizer & Sequence Domain** — Narrow `Tokenizer` interface (`Encode`, `Decode`, `VocabSize`, `EOSTokenID`) + `Sequence` state machine tracking tokens, prefill cursor, sampling parameters, lifecycle state, finish reason, and timestamps.
2. **Paged KV Cache & Block Manager** — `BlockManager` interface (`CanAllocate`, `Allocate`, `CanAppendSlot`, `AppendSlot`, `Free`, `BlockTable`, `Stats`) backed by a flat `[]float32` tensor slab partitioned into fixed-size physical blocks, with free list, per-sequence block tables, ref-counts, chained content-hash prefix index, and LRU eviction queue.
3. **Model Runner & Sampler** — `ModelRunner` interface (`Execute(batch, kvCache) -> logits`) implemented by `ToyModelRunner` (and optionally `TinyTransformerRunner`), plus a pure-function `Sampler` (greedy, temperature, top-k, top-p, seeded).
4. **Continuous-Batching Scheduler** — `Scheduler` interface managing FIFO waiting queue, running batch, `max_num_seqs`, `max_num_batched_tokens` (chunked prefill), KV-block admission control, and LIFO preemption via recomputation.
5. **Serving Engine (Actor Loop)** — Single-owner goroutine coordinating scheduler + KV cache + runner + sampler, accepting requests/cancellations over channels and pushing token deltas to per-request channels.
6. **OpenAI-Compatible HTTP & SSE Server** — Standard-library `net/http` + `encoding/json` server exposing `/health`, `/metrics`, `/v1/completions`, and `/v1/chat/completions` with `http.Flusher` SSE streaming and `r.Context()` abort propagation.
7. **Metrics & Load Generator** — Concurrency-safe metrics aggregator (TTFT, TPOT, throughput, utilization, hit rate) plus a concurrent Go CLI load generator.

## Testing Decisions

- Assert **external observable behavior and invariants** (HTTP status codes, SSE framing, token determinism, KV block conservation, preemption recovery, prefix sharing counts, race freedom).
- Use table-driven tests and always verify with `go test -race ./...`.
- Test every core module in isolation plus end-to-end HTTP integration tests via `httptest.Server`.

## Out of Scope

- GPU/CUDA/Metal kernels or CGO bindings to external C++/Python runtimes.
- Distributed multi-node serving, tensor/pipeline parallelism, or disaggregated prefill/decode.
- Swap-to-CPU-RAM preemption (we use recomputation preemption).
- Production concerns: auth/API keys, rate limiting, TLS, billing, LoRA, speculative decoding, quantization.
