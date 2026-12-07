# vLLM.go

> A self-contained, pure-Go educational LLM model serving engine inspired by [vLLM](https://github.com/vllm-project/vllm).
>
> **North Star:** Learn **Go** and **LLM model serving internals** together from first principles—zero GPU, zero CGO, zero external ML runtimes, zero third-party web frameworks.

---

## Why This Project Exists

Production inference engines like vLLM are written across Python, C++, and CUDA and span hundreds of thousands of lines. That makes it hard to see the core ideas—**continuous batching**, **PagedAttention (Paged KV Cache)**, **preemption**, **chunked prefill**, **prefix caching**, and **SSE streaming**—in isolation.

At the same time, learning Go from syntax tutorials alone rarely teaches Go's real superpowers: goroutines, channels, `context.Context` cancellation, interfaces, memory layout, and table-driven race-tested code.

**vLLM.go** pairs both worlds. Each vertical slice builds one real serving concept on top of one idiomatic Go skill, tested end-to-end on your laptop.

---

## Start Here (Reading Order)

Before writing your first line of Go, skim these four short guides in order:

1. [**Model Serving Concepts (`docs/model-serving-concepts.md`)**](./docs/model-serving-concepts.md) — Plain-English mental model of prefill vs. decode, KV cache, continuous batching, PagedAttention, preemption, prefix caching, and TTFT/TPOT.
2. [**Go for Beginners (`docs/go-for-beginners.md`)**](./docs/go-for-beginners.md) — Just enough Go to build this repo, mapped directly to the slices you will implement.
3. [**Architecture Guide (`docs/architecture.md`)**](./docs/architecture.md) + [**Excalidraw Diagram (`docs/architecture.excalidraw`)**](./docs/architecture.excalidraw) — How every component connects via HTTP, Go channels, and the Paged KV Cache.
4. [**Product Requirements (`docs/PRD.md`)**](./docs/PRD.md) — Full scope, user stories, module boundaries, and testing philosophy (also tracked in [GitHub Issue #1](https://github.com/Ravicha2/vLLM.go/issues/1)).

> **Tip for viewing the diagram:** Open `docs/architecture.excalidraw` in [excalidraw.com](https://excalidraw.com) (File → Open) or with the VS Code **Excalidraw Editor** extension.

---

## Learning Roadmap & Issue Walkthroughs

Work through the slices **in order**. Every slice is a **tracer bullet**: a thin vertical slice that runs end-to-end and is verifiable with `curl` and `go test -race ./...`.

| Order | GitHub Issue | Slice | Type | Serving Concept | Go Concepts | Walkthrough |
| :---: | :---: | --- | :---: | --- | --- | --- |
| 0 | [#1](https://github.com/Ravicha2/vLLM.go/issues/1) | PRD | `prd` | Full System Scope | Module Boundaries | [docs/PRD.md](./docs/PRD.md) |
| 1 | [#2](https://github.com/Ravicha2/vLLM.go/issues/2) | Walking Skeleton | `HITL` | OpenAI HTTP API & Health | `go.mod`, `net/http`, JSON, `httptest`, graceful shutdown | [Walkthrough #2](./docs/walkthroughs/issue-02-walking-skeleton.md) |
| 2 | [#3](https://github.com/Ravicha2/vLLM.go/issues/3) | Tokenizer, Runner & Sampler | `AFK` | Token IDs, Autoregressive Loop, Sampling | Interfaces, `iota`, slices, `math/rand/v2` | [Walkthrough #3](./docs/walkthroughs/issue-03-tokenizer-runner-sampler.md) |
| 3 | [#4](https://github.com/Ravicha2/vLLM.go/issues/4) | SSE Streaming & Cancellation | `AFK` | Low-Latency Token Streaming & Abort | Goroutines, channels, `select`, `context.Context`, `http.Flusher` | [Walkthrough #4](./docs/walkthroughs/issue-04-sse-streaming-cancel.md) |
| 4 | [#5](https://github.com/Ravicha2/vLLM.go/issues/5) | Continuous Batching | `AFK` | Iteration-Level Scheduling | Actor loop, FIFO queues, `sync.WaitGroup`, `-race` | [Walkthrough #5](./docs/walkthroughs/issue-05-continuous-batching.md) |
| 5 | [#6](https://github.com/Ravicha2/vLLM.go/issues/6) | Paged KV Cache | `HITL` | PagedAttention & Block Tables | Flat `[]float32` slabs, free-lists, maps, sentinel errors | [Walkthrough #6](./docs/walkthroughs/issue-06-paged-kv-cache.md) |
| 6 | [#7](https://github.com/Ravicha2/vLLM.go/issues/7) | Preemption & Chunked Prefill | `AFK` | Memory Pressure Recovery & Token Budgets | LIFO eviction, state machines, stress tests | [Walkthrough #7](./docs/walkthroughs/issue-07-preemption-chunked-prefill.md) |
| 7 | [#8](https://github.com/Ravicha2/vLLM.go/issues/8) | Automatic Prefix Caching | `AFK` | Shared KV Blocks & Ref-Counting | Chained hashing, ref-counting, LRU eviction | [Walkthrough #8](./docs/walkthroughs/issue-08-prefix-caching.md) |
| 8 | [#9](https://github.com/Ravicha2/vLLM.go/issues/9) | Chat API, Metrics & Loadgen | `AFK` | TTFT, TPOT, Utilization & Benchmarking | `sync/atomic`, `flag` CLI, worker pools, `go test -bench` | [Walkthrough #9](./docs/walkthroughs/issue-09-chat-metrics-loadgen.md) |
| 9 | [#10](https://github.com/Ravicha2/vLLM.go/issues/10) | *(Stretch)* Tiny Transformer | `HITL` | Real Float32 Transformer over Paged KV | `encoding/binary`, float32 math, interface polymorphism | [Walkthrough #10](./docs/walkthroughs/issue-10-tiny-transformer.md) |

---

## How to Study Each Slice

1. Read the issue on GitHub (`gh issue view <number>`) to understand the acceptance criteria.
2. Read the matching walkthrough in `docs/walkthroughs/`.
3. Create a branch (`git checkout -b slice-1-walking-skeleton`), implement the slice yourself, and write tests before looking up solutions.
4. Verify with:
   ```bash
   go test -v -race ./...
   go vet ./...
   ```
5. Run the manual `curl` / CLI experiment at the bottom of each walkthrough so you **see** the serving behavior live.

---

## Prerequisites

- **Go 1.22+** (this workspace has Go 1.26.5 installed; check with `go version`)
- **curl** and **jq** (optional, for pretty-printing JSON responses)
- **GitHub CLI (`gh`)** (optional, for viewing/closing issues from your terminal)
