# Walkthrough #4 (Slice 3): Token Streaming (SSE) & Client Disconnect Cancellation

> **GitHub Issue:** [#4](https://github.com/Ravicha2/vLLM.go/issues/4) · **Type:** `AFK` · **Blocked by:** [#3](https://github.com/Ravicha2/vLLM.go/issues/3)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Why LLMs stream tokens via Server-Sent Events (SSE) | Goroutines, typed channels (`chan`, `<-chan`), `select` |
| Decoupling HTTP handlers from the Engine execution loop | Single-owner actor goroutine pattern |
| Propagating client disconnects to abort wasted GPU/CPU steps | `context.Context` (`r.Context().Done()`), `sync.WaitGroup` |
| Catching concurrency bugs early | Go's race detector (`go test -race ./...`) |

---

## Mental Model

In Slice 2, the HTTP handler ran the generation loop directly. That makes it impossible to share a batch across multiple HTTP requests later!

In Slice 3, we introduce the **`Engine` goroutine**:

```
HTTP Handler Goroutine (per client)              Engine Goroutine (single background loop)
───────────────────────────────────              ─────────────────────────────────────────
1. Build Sequence + req.Context()
2. ch := engine.Submit(ctx, seq) ──submitCh───▶  3. Receives request
                                                 4. Runs prefill + decode loop
                                                 5. After EACH token:
6. Reads ev := <-ch  ◀──────────tokenCh────────     sends TokenEvent{Text, FinishReason}
   Writes "data: {...}\n\n"
   Flushes TCP socket!
                                                 7. When finished (or aborted):
8. Loop ends, writes "data: [DONE]\n\n"             closes tokenCh!

   (If client disconnects early:)
   <-r.Context().Done() ────────abortCh───────▶  Engine immediately stops generating!
```

---

## Suggested Packages & Files

```
pkg/engine/
  engine.go        # Engine struct, TokenEvent, Submit(), Run(ctx), abort handling
  engine_test.go   # Streaming delivery, cancellation, shutdown & -race tests
pkg/server/
  server.go        # Wire Engine, add "stream": true SSE handler + non-stream collector
  server_test.go   # Add SSE framing & mid-stream disconnect tests
```

---

## Step-by-Step Build Plan

### Step 1: Define `TokenEvent` and `Engine` (`pkg/engine/engine.go`)
```go
type TokenEvent struct {
    SeqID        string
    TokenID      int
    DeltaText    string
    FinishReason sequence.FinishReason
    Err          error
}

type Engine struct {
    runner    model.ModelRunner
    tokenizer tokenizer.Tokenizer

    submitCh chan *activeRequest
    abortCh  chan string
    doneCh   chan struct{}
}
```
Where `activeRequest` pairs a `*sequence.Sequence` with its output channel `outCh chan TokenEvent`.

### Step 2: Implement `Submit(ctx context.Context, seq *sequence.Sequence) (<-chan TokenEvent, error)`
1. Create a buffered output channel: `outCh := make(chan TokenEvent, 32)`.
2. Send the request onto `e.submitCh` inside a `select` against `ctx.Done()` and `e.doneCh` (so `Submit` never hangs if the engine is shutting down!).
3. Spawn a tiny watcher goroutine (or monitor `ctx.Done()` when reading) so that if `ctx` cancels before `outCh` closes, `seq.ID` is sent to `e.abortCh` (non-blocking or `select` with `e.doneCh` so it never leaks!).

> **Important Channel Ownership Rule in Go:**
> **Only the sender (`Engine` goroutine) ever closes `outCh`!** Never close a channel from the receiver (HTTP handler) side, or the sender will panic with `send on closed channel`.

### Step 3: Run the Engine Loop (`Run(ctx context.Context)`)
In Slice 3 (still 1 request at a time; Slice 4 adds continuous batching):
1. Wait on `select` for `<-ctx.Done()` or `req := <-e.submitCh`.
2. While executing a request's decode steps, check `select` on `<-ctx.Done()` and `<-e.abortCh` **between every token step**!
3. If aborted: mark sequence `FinishAbort`, close `req.outCh`, and stop immediately.
4. On each token: send `TokenEvent` on `req.outCh` (guard with `select` against `ctx.Done()` / abort so a slow dead client can't deadlock the engine!).
5. When done, `close(req.outCh)`.
6. On exit (`defer close(e.doneCh)`), close any remaining channels cleanly.

### Step 4: Implement SSE Streaming in `pkg/server`
Add `Stream bool \`json:"stream"\`` to `CompletionRequest`.
- **If `!req.Stream`**: read all events from `tokenCh`, accumulate `strings.Builder` text and token count, then write the same single JSON `CompletionResponse` as Slice 2.
- **If `req.Stream`**:
  1. Set headers:
     ```go
     w.Header().Set("Content-Type", "text/event-stream")
     w.Header().Set("Cache-Control", "no-cache")
     w.Header().Set("Connection", "keep-alive")
     ```
  2. Obtain a flusher: `rc := http.NewResponseController(w)`.
  3. For each `ev` from `tokenCh`:
     - Marshal an OpenAI chunk (`object: "text_completion"`, `choices: [{index: 0, text: ev.DeltaText, finish_reason: ...}]`).
     - `fmt.Fprintf(w, "data: %s\n\n", payload)`
     - `_ = rc.Flush()`
  4. When `tokenCh` closes normally, write `data: [DONE]\n\n` and flush.

### Step 5: Wire Engine Lifecycle into `cmd/server/main.go`
Start `go engine.Run(ctx)` before `srv.ListenAndServe()`. When `Ctrl+C` fires, both HTTP server and Engine share `ctx` and shut down cleanly!

---

## Common Go Pitfalls to Watch Out For

1. **Goroutine leak on client disconnect**: If the HTTP handler returns early because `r.Context()` cancelled, and the Engine tries to do a blocking send `req.outCh <- ev` on a full buffer, the Engine hangs forever! Fix: inside the Engine, check abort/context or drop send if client context is done.
2. **Double-closing a channel**: Panics in Go! Keep a single helper `finishRequest(req, reason)` inside the Engine that closes `req.outCh` in exactly one place.
3. **Buffering proxies / curl**: Always pass `curl -N` (`--no-buffer`) when testing SSE from your terminal so curl prints each token the instant it arrives!

---

## Verify It Live

```bash
# 1. Run with the race detector!
go test -v -race ./...

# 2. Start server with 150ms decode delay so you can watch tokens stream visually
go run ./cmd/server --prefill-delay 200ms --decode-delay 150ms

# 3. Stream tokens live (-N disables curl output buffering!)
curl -N http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"go channels stream tokens","max_tokens":15,"stream":true,"temperature":0}'

# 4. Mid-stream cancel test: start a 100-token stream and hit Ctrl+C after 1 second.
# Check server logs to confirm the Engine logged an immediate abort!
```

---

## Reflection Questions

1. Why is `only the sender closes a channel` one of the most important rules in Go?
2. What happens if `outCh` has buffer size `0` (unbuffered) vs `32` (buffered) when a client reads slightly slower than the Engine generates tokens?
3. Look at your `Engine.Run` loop: right now it finishes Request A before reading Request B from `submitCh`. What small change will let Request A and Request B share the exact same `Runner.Execute(batch)` call? (That's Slice 4!)
