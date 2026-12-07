# vLLM.go Architecture Guide

> **Visual Diagram:** Open [`docs/architecture.excalidraw`](./architecture.excalidraw) in [excalidraw.com](https://excalidraw.com) or the VS Code Excalidraw extension alongside this document.

---

## High-Level Component Map

`vLLM.go` runs as a **single self-contained Go binary** with clear internal service boundaries connected by Go **interfaces** and **channels**.

```
                        HTTP / JSON / SSE
  [Clients / loadgen] ────────────────────▶ [HTTP Server (pkg/server)]
                                              │  │  ▲
                                   submitCh   │  │  │  per-request tokenCh
                                   abortCh    │  │  │  (buffered chan TokenEvent)
                                              ▼  ▼  │
                                       ┌──────────────────────────┐
                                       │  Serving Engine          │
                                       │  (pkg/engine actor loop) │
                                       └──────┬───────┬──────┬────┘
                                              │       │      │
                          ┌───────────────────┘       │      └──────────────────┐
                          ▼                           ▼                         ▼
             ┌────────────────────────┐   ┌───────────────────────┐   ┌──────────────────┐
             │ Scheduler              │   │ ModelRunner interface │   │ Sampler          │
             │ (pkg/scheduler)        │   │ (pkg/model)           │   │ (pkg/sampler)    │
             │ • Waiting Queue (FIFO) │   │ • ToyModelRunner      │   │ • Greedy / Temp  │
             │ • Running Batch        │   │ • TinyTransformer     │   │ • Top-K / Top-P  │
             │ • Chunked Prefill      │   │   (Slice 9 stretch)   │   │ • Seeded RNG     │
             │ • LIFO Preemption      │   └───────────┬───────────┘   └──────────────────┘
             └───────────┬────────────┘               │
                         │ Allocate / Free /          │ Read / Write K,V
                         │ Prefix Match               │ via BlockTable
                         ▼                            ▼
             ┌────────────────────────────────────────────────────┐
             │ Paged KV Cache & BlockManager (pkg/kvcache)        │
             │ • Block Tables: seqID -> []physicalBlockID         │
             │ • Free List + Prefix Hash Index + RefCounts + LRU  │
             │ • Physical KV Slab: flat []float32                 │
             └────────────────────────────────────────────────────┘

  Sidecar: [Tokenizer (pkg/tokenizer)]  &  [Metrics (pkg/metrics)] ──▶ GET /metrics
```

---

## Tracing One Request End-to-End

Follow a `POST /v1/completions` request with `"stream": true` through all 7 modules:

1. **Ingress (`pkg/server`)**
   - Decodes JSON request, validates prompt/sampling parameters, records arrival timestamp.
   - Calls `tokenizer.Encode(prompt)` to produce `promptTokenIDs []int`.
   - Creates a `Sequence` and calls `engine.Submit(r.Context(), seq)`, receiving a read-only `<-chan TokenEvent`.
2. **Submission (`pkg/engine` ← channel)**
   - The HTTP handler goroutine pushes the request onto `engine.submitCh` (non-blocking w.r.t. other HTTP handlers).
   - If the HTTP client disconnects, `r.Context().Done()` fires and sends the `seqID` onto `engine.abortCh`.
3. **Scheduling (`pkg/scheduler`)**
   - On each engine iteration, `scheduler.Schedule()` decides **which sequences run in this step** and **how many tokens each processes**:
     - First, advances already-`Running` sequences. If a sequence crosses a `block_size` boundary, asks `BlockManager.AppendSlot(seqID)`. If `ErrOutOfBlocks` is returned, triggers **LIFO preemption** on the newest running sequence (freeing its blocks and returning it to the front of `Waiting`).
     - Second, admits `Waiting` sequences while `len(running) < max_num_seqs`, token budget remains (`max_num_batched_tokens`), and `BlockManager.CanAllocate` succeeds.
     - On admission, checks **Prefix Cache** for matching full prefix blocks; any hits increment `refCount` and skip prefill for those tokens!
4. **Execution (`pkg/model` + `pkg/kvcache`)**
   - Engine passes the scheduled batch + block tables + KV slab to `runner.Execute(batch, kvStore)`.
   - For each token in the batch, the runner computes K and V and writes them into the exact physical slot:
     ```
     logicalBlock  = tokenPos / blockSize
     slotInBlock   = tokenPos % blockSize
     physicalBlock = blockTable[logicalBlock]
     ```
   - Returns one `[]float32` logits vector per sequence that finished its prefill (or is in decode).
5. **Sampling (`pkg/sampler`)**
   - Converts each sequence's logits vector into the next `tokenID` using the sequence's `SamplingParams` (`temperature`, `top_k`, `top_p`, `seed`).
6. **Streaming & Completion (`pkg/engine` → `pkg/server`)**
   - Engine appends `tokenID` to the `Sequence`, decodes the delta text, checks stop conditions (`max_tokens`, EOS, stop strings), updates `Metrics` (TTFT on first token, TPOT on subsequent tokens), and sends a `TokenEvent` on the sequence's `tokenCh`.
   - The HTTP handler receives the event, marshals an OpenAI SSE chunk `data: {...}\n\n`, and calls `Flusher.Flush()`.
   - When the sequence finishes (or is aborted), `BlockManager.Free(seqID)` decrements block ref-counts (moving zero-ref cached blocks to the LRU queue and uncached blocks back to the free list), `tokenCh` is closed, and the HTTP handler writes `data: [DONE]\n\n`.

---

## Concurrency & Ownership Rules (Why There Are No Tangled Locks)

| Data Structure | Owner Goroutine | Synchronization Mechanism |
| --- | --- | --- |
| `Scheduler` (`waiting`, `running`) | Engine loop goroutine **only** | Single-owner actor (no mutex needed) |
| `BlockManager` (block tables, free list, prefix cache, KV slab) | Engine loop goroutine **only** | Single-owner actor (no mutex needed) |
| `ModelRunner` | Engine loop goroutine **only** | Single-owner actor (no mutex needed) |
| Request submission & abort | HTTP handler goroutines → Engine | Go channels (`submitCh`, `abortCh`) |
| Token output stream | Engine → 1 HTTP handler goroutine | Per-request buffered `chan TokenEvent` |
| `Metrics` | Written by Engine/Server, read by `/metrics` | `sync/atomic` + short `sync.RWMutex` for histograms |

This design mirrors modern single-process async engine cores (like vLLM v1's `EngineCore` loop) and makes `go test -race ./...` easy to reason about.

---

## Configuration Knobs (Flags)

| Flag | Default | Slice Introduced | What It Lets You Observe |
| --- | --- | :---: | --- |
| `--addr` | `:8080` | #2 (Slice 1) | HTTP listen address |
| `--prefill-delay` | `15ms` | #3 (Slice 2) | Simulated compute-bound prefill latency |
| `--decode-delay` | `10ms` | #3 (Slice 2) | Simulated memory-bound decode step latency |
| `--max-num-seqs` | `4` | #5 (Slice 4) | Max concurrent sequences in a continuous batch |
| `--num-blocks` | `32` | #6 (Slice 5) | Total physical KV blocks in the pool (lower it to force preemption!) |
| `--block-size` | `4` | #6 (Slice 5) | Tokens per physical KV block |
| `--max-num-batched-tokens` | `16` | #7 (Slice 6) | Per-step token budget (enables chunked prefill) |
| `--enable-prefix-cache` | `true` | #8 (Slice 7) | Toggle automatic prefix caching to compare TTFT |
| `--runner` | `toy` | #10 (Slice 9) | Switch between `toy` and `tiny-llama` |
