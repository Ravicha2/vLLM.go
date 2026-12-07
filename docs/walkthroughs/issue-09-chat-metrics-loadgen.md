# Walkthrough #9 (Slice 8): Chat Completions API, Observability Metrics & Concurrent Load Generator

> **GitHub Issue:** [#9](https://github.com/Ravicha2/vLLM.go/issues/9) · **Type:** `AFK` · **Blocked by:** [#7](https://github.com/Ravicha2/vLLM.go/issues/7), [#8](https://github.com/Ravicha2/vLLM.go/issues/8)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| OpenAI `/v1/chat/completions` prompt templating & delta chunks | Struct composition & SSE delta formatting |
| Core LLM serving SLIs: TTFT, TPOT, throughput, KV utilization, hit rate | `sync/atomic`, `sync.RWMutex`, percentile math (`slices.Sort`) |
| Seeing continuous batching & prefix caching under real concurrency | Writing a second CLI binary (`cmd/loadgen`), worker pools, `net/http.Client` |
| Measuring Go code performance cleanly | Writing microbenchmarks (`go test -bench=. -benchmem`) |

---

## Mental Model

You built all the core internals of vLLM—now make them **visible and measurable**!

```
                    ┌─────────────────────────────────────────┐
  cmd/loadgen       │  vLLM.go Server                         │
  (N goroutines) ───┼─▶ POST /v1/chat/completions (SSE)       │
                    │  └─▶ Engine ─▶ Metrics Collector        │
  GET /metrics  ◀───┼────── JSON Snapshot:                    │
                    │        • running_seqs / waiting_seqs    │
                    │        • kv_cache_utilization_pct       │
                    │        • prefix_cache_hit_rate          │
                    │        • preemptions_total              │
                    │        • ttft_ms (avg / p50 / p95)      │
                    │        • tpot_ms (avg / p50 / p95)      │
                    │        • output_tokens_per_sec          │
                    └─────────────────────────────────────────┘
```

---

## Suggested Packages & Files

```
pkg/metrics/
  metrics.go         # Metrics collector (atomic counters + bounded latency ring/slice + Snapshot JSON)
  metrics_test.go    # Concurrency-safe tests + percentile verification
pkg/server/
  chat.go            # POST /v1/chat/completions + chat message prompt formatter + SSE chunk writer
  server.go          # Register GET /metrics and POST /v1/chat/completions
  server_test.go     # Tests for chat sync, chat SSE, and /metrics values
cmd/loadgen/
  main.go            # Standalone concurrent Go load generator CLI
```

---

## Step-by-Step Build Plan

### Step 1: Build `pkg/metrics`
Track both **counters** (via `atomic.Int64`) and **latency samples** (protected by a short `sync.RWMutex`):
```go
type Snapshot struct {
    RequestsTotal        int64   `json:"requests_total"`
    RequestsCompleted    int64   `json:"requests_completed"`
    RequestsAborted      int64   `json:"requests_aborted"`
    OutputTokensTotal    int64   `json:"output_tokens_total"`
    PreemptionsTotal     int64   `json:"preemptions_total"`
    PrefixCacheHits      int64   `json:"prefix_cache_hits"`
    PrefixCacheMisses    int64   `json:"prefix_cache_misses"`
    PrefixCacheHitRate   float64 `json:"prefix_cache_hit_rate"`
    RunningSeqs          int     `json:"running_seqs"`
    WaitingSeqs          int     `json:"waiting_seqs"`
    KVBlocksUsed         int     `json:"kv_blocks_used"`
    KVBlocksTotal        int     `json:"kv_blocks_total"`
    KVUtilizationPct     float64 `json:"kv_utilization_pct"`
    TTFTAvgMs            float64 `json:"ttft_avg_ms"`
    TTFTP50Ms            float64 `json:"ttft_p50_ms"`
    TTFTP95Ms            float64 `json:"ttft_p95_ms"`
    TPOTAvgMs            float64 `json:"tpot_avg_ms"`
    TPOTP50Ms            float64 `json:"tpot_p50_ms"`
    TPOTP95Ms            float64 `json:"tpot_p95_ms"`
    ThroughputTokPerSec  float64 `json:"throughput_tok_per_sec"`
}
```
Wire recordings cleanly inside `Engine`:
- Record `seq.CreatedAt = time.Now()` on submit.
- On the **first** generated token for `seq`: `metrics.RecordTTFT(time.Since(seq.CreatedAt))`, store `seq.LastTokenAt = now`.
- On every **subsequent** token: `metrics.RecordTPOT(time.Since(seq.LastTokenAt))`, update `seq.LastTokenAt = now`.
- After each `Schedule()` / `Step()`: update live gauges (`RunningSeqs`, `WaitingSeqs`, `KVBlocksUsed`, `KVBlocksTotal`), plus increment `PreemptionsTotal` and prefix hit/miss counters.

### Step 2: Add `GET /metrics` to `pkg/server`
Return `200 OK` with `metrics.Snapshot()` serialized as JSON!

### Step 3: Add `POST /v1/chat/completions` (`pkg/server/chat.go`)
Support the standard OpenAI chat schema:
```go
type ChatMessage struct {
    Role    string `json:"role"`    // "system", "user", "assistant"
    Content string `json:"content"`
}

type ChatCompletionRequest struct {
    Model       string        `json:"model"`
    Messages    []ChatMessage `json:"messages"`
    MaxTokens   int           `json:"max_tokens"`
    Temperature *float64      `json:"temperature,omitempty"`
    TopK        int           `json:"top_k,omitempty"`
    TopP        *float64      `json:"top_p,omitempty"`
    Seed        *uint64       `json:"seed,omitempty"`
    Stop        []string      `json:"stop,omitempty"`
    Stream      bool          `json:"stream"`
}
```
- **Prompt formatting**: Convert `Messages` into a deterministic prompt string (e.g., `"<role>: <content>\n"` per message ending with `"assistant: "`).
  - *Bonus*: Because `system` comes first, repeated chat calls with the same system message **automatically hit your Slice 7 Prefix Cache**!
- **Sync response**: `object: "chat.completion"`, `choices: [{index: 0, message: {role: "assistant", content: text}, finish_reason: ...}]`.
- **Streaming SSE response**: `object: "chat.completion.chunk"`, `choices: [{index: 0, delta: {content: ev.DeltaText}, finish_reason: ...}]`, ending in `data: [DONE]\n\n`.

### Step 4: Build the Concurrent Load Generator (`cmd/loadgen/main.go`)
A super useful Go CLI using `flag`, `net/http`, `bufio.Scanner`, and a goroutine worker pool (`sync.WaitGroup`):
- Flags:
  - `--url` (default `http://localhost:8080/v1/chat/completions`)
  - `--concurrency` (default `8`)
  - `--requests` (default `32`)
  - `--max-tokens` (default `16`)
  - `--shared-prefix` (default `true` — sends a shared system prompt across all requests!)
  - `--stream` (default `true`)
- Each worker pulls jobs from a channel, sends the HTTP request, parses SSE lines with `bufio.Scanner`, records client-side TTFT (time to first `data:` chunk) and total latency, and reports results back to a results channel.
- At the end, fetch `GET /metrics` from the server and print a crisp summary table!

### Step 5: Write Benchmarks (`go test -bench`)
Add at least two Go benchmarks:
- `BenchmarkBlockManagerAllocFree` in `pkg/kvcache`
- `BenchmarkSamplerTopP` in `pkg/sampler`

---

## Common Go Pitfalls to Watch Out For

1. **Forgetting to close `resp.Body` in `cmd/loadgen`**: Always `defer resp.Body.Close()` AND drain the body—otherwise Go's HTTP client cannot reuse TCP connections!
2. **Reading un-synchronized fields in `/metrics`**: Never have `handleMetrics` directly read `scheduler.running` or `bm.freeBlocks` (those belong to the Engine goroutine → instant data race!). Always publish snapshots/counters into `Metrics` from the Engine goroutine.
3. **Percentile on empty slice**: Guard `len(samples) == 0` returning `0.0` instead of indexing `samples[-1]` and panicking.

---

## Verify It Live (The Payoff Experiments!)

```bash
go test -v -race ./...
go test -bench=. -benchmem ./pkg/kvcache ./pkg/sampler

# Experiment 1: Compare Prefix Cache ON vs OFF!
# Terminal 1:
go run ./cmd/server --enable-prefix-cache=true --prefill-delay=100ms --decode-delay=10ms --num-blocks=64
# Terminal 2:
go run ./cmd/loadgen --concurrency=8 --requests=24 --shared-prefix=true

# Now restart Terminal 1 with --enable-prefix-cache=false and re-run loadgen.
# Compare TTFT p50/p95 and prefix_cache_hit_rate!

# Experiment 2: Trigger Preemption under load!
# Restart Terminal 1 with --num-blocks=8 --max-num-seqs=6
# Re-run loadgen and inspect preemptions_total and kv_utilization_pct in /metrics!
```

---

## Reflection Questions

1. Why do LLM serving dashboards separate **TTFT** and **TPOT** instead of just measuring overall HTTP request latency?
2. In your loadgen experiment, how much did `--enable-prefix-cache=true` reduce TTFT p50 and p95? Why didn't it change TPOT?
3. When you lowered `--num-blocks` to force preemptions, what happened to TTFT vs. TPOT?
