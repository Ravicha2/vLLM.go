# Go for Beginners (Tailored to vLLM.go)

You do **not** need to memorize all of Go before starting Slice 1. This cheatsheet covers the exact Go idioms you will use across Slices 1–9, with examples drawn directly from model serving.

---

## 1. Project Structure & Modules (Slice 1)

Every Go project starts with a `go.mod` file (`go mod init github.com/Ravicha2/vLLM.go`).

```
vLLM.go/
├── go.mod                  # Module name & Go version
├── cmd/
│   ├── server/main.go      # Entrypoint: parses flags, wires components, starts HTTP server
│   └── loadgen/main.go     # Slice 8: concurrent load testing CLI
└── pkg/                    # Reusable, testable packages (one folder = one package)
    ├── tokenizer/
    ├── sequence/
    ├── sampler/
    ├── kvcache/
    ├── model/
    ├── scheduler/
    ├── engine/
    ├── metrics/
    └── server/
```

**Visibility rule (no `public`/`private` keywords!):**
- `CapitalizedName` → **exported** (visible to other packages).
- `lowercaseName` → **unexported** (private to the same package).

---

## 2. Structs, Methods & JSON Tags (Slice 1–2)

Go has no classes or inheritance. You define data with `struct` and attach behavior with **methods**.

```go
type CompletionRequest struct {
    Model       string   `json:"model"`
    Prompt      string   `json:"prompt"`
    MaxTokens   int      `json:"max_tokens"`
    Temperature *float64 `json:"temperature,omitempty"` // pointer distinguishes omitted vs 0.0!
    Stream      bool     `json:"stream"`
}
```

> **Pro tip for Slice 2:** Why `*float64` for `Temperature`? In Go, a plain `float64` defaults to `0.0` when omitted from JSON—making it impossible to tell if the user omitted `temperature` (should default to e.g. `1.0` or `0.7`) vs. explicitly passed `"temperature": 0` (greedy decoding!). A pointer is `nil` when omitted and non-nil when provided.

### Value Receiver vs. Pointer Receiver
```go
// Value receiver: gets a COPY (good for small read-only methods)
func (s Sequence) TotalTokens() int {
    return len(s.PromptTokens) + len(s.OutputTokens)
}

// Pointer receiver: mutates the ACTUAL struct (use whenever modifying state or for large structs)
func (s *Sequence) AppendToken(id int) {
    s.OutputTokens = append(s.OutputTokens, id)
}
```
Rule of thumb: if *any* method on a type needs a pointer receiver (`*T`), use pointer receivers consistently on its methods.

---

## 3. Enums with `iota` (Slice 2)

Go uses typed constants with `iota`:

```go
type State int

const (
    StateWaiting State = iota // 0
    StateRunning              // 1
    StatePreempted            // 2
    StateFinished             // 3
)

func (s State) String() string {
    switch s {
    case StateWaiting:
        return "waiting"
    case StateRunning:
        return "running"
    case StatePreempted:
        return "preempted"
    case StateFinished:
        return "finished"
    default:
        return "unknown"
    }
}
```

---

## 4. Interfaces (Implicit Satisfaction!) (Slice 2, 5, 9)

In Go, you never write `implements ModelRunner`. Any type that has the matching methods **automatically** satisfies the interface!

```go
type ModelRunner interface {
    Execute(batch []ScheduledSeq, kv *kvcache.KVStore) ([][]float32, error)
}
```

Both `ToyModelRunner` (Slice 2) and `TinyTransformerRunner` (Slice 9) satisfy `ModelRunner` simply by having an `Execute(...)` method with that exact signature. Keep interfaces **small** (1–5 methods) and defined near the consumer.

---

## 5. Error Handling & Sentinel Errors (Slice 1, 5)

Go does not have exceptions (`try`/`catch`). Functions return `(result, error)`:

```go
var ErrOutOfBlocks = errors.New("kvcache: out of free physical blocks")

blockID, err := bm.AppendSlot(seqID)
if errors.Is(err, kvcache.ErrOutOfBlocks) {
    // Handle memory pressure cleanly by triggering preemption!
} else if err != nil {
    return fmt.Errorf("append kv slot for %s: %w", seqID, err)
}
```

Always wrap errors with `%w` so callers can inspect them with `errors.Is`.

---

## 6. Slices, Maps & Pre-allocation (Slice 2, 5)

A **slice** (`[]T`) is a lightweight header `(pointer, len, cap)` over a backing array:

```go
// Pre-allocate a flat memory slab for the Paged KV Cache (Slice 5):
// shape conceptually: [numBlocks][2 (K & V)][blockSize][kvDim]
slab := make([]float32, numBlocks * 2 * blockSize * kvDim)

// Pre-allocate capacity when you know roughly how many items you'll append:
out := make([]int, 0, len(promptTokens))
```

> **Gotcha:** Assigning a slice `b := a` shares the same backing array! If you need an independent copy (e.g., returning a snapshot of a block table), copy it: `cp := slices.Clone(table)`.

---

## 7. Goroutines, Channels, `select` & `context.Context` (Slice 3–4)

This is where Go shines for model serving.

- **Goroutine**: Lightweight green thread started with `go fn()`. You can easily run thousands of them.
- **Channel**: Typed pipe for safe communication between goroutines (`ch := make(chan TokenEvent, 16)`).
- **`select`**: Wait on multiple channel operations at once (like a race between new requests, cancellations, and shutdown).
- **`context.Context`**: Carries deadlines and cancellation signals down the call stack (for example, `r.Context()` is automatically cancelled if an HTTP client closes its connection!).

```go
// Actor pattern used by pkg/engine (Slice 3 & 4):
func (e *Engine) runLoop(ctx context.Context) {
    for {
        select {
        case <-ctx.Done():
            e.abortAll()
            return
        case req := <-e.submitCh:
            e.scheduler.AddRequest(req)
        case id := <-e.abortCh:
            e.scheduler.Abort(id)
        default:
            if e.scheduler.HasWork() {
                e.step() // run 1 continuous-batching iteration!
            } else {
                // Block until work arrives or ctx is cancelled (no busy-spin CPU burn!)
                select {
                case <-ctx.Done():
                    e.abortAll()
                    return
                case req := <-e.submitCh:
                    e.scheduler.AddRequest(req)
                case id := <-e.abortCh:
                    e.scheduler.Abort(id)
                }
            }
        }
    }
}
```

**Why the Actor Pattern?** Because only `runLoop` ever touches `scheduler` and `blockManager`, you avoid tangled mutexes and deadlocks—HTTP handler goroutines simply send messages over channels!

---

## 8. HTTP & Server-Sent Events (SSE) (Slice 1, 3)

Go's standard `net/http` (Go 1.22+) supports method + path routing out of the box:

```go
mux := http.NewServeMux()
mux.HandleFunc("GET /health", s.handleHealth)
mux.HandleFunc("POST /v1/completions", s.handleCompletions)
```

For SSE streaming (`stream: true`), use `http.ResponseController` (or `w.(http.Flusher)`):

```go
w.Header().Set("Content-Type", "text/event-stream")
w.Header().Set("Cache-Control", "no-cache")
w.Header().Set("Connection", "keep-alive")
rc := http.NewResponseController(w)

for ev := range tokenCh {
    data, _ := json.Marshal(ev)
    fmt.Fprintf(w, "data: %s\n\n", data)
    _ = rc.Flush() // push immediately over TCP!
}
fmt.Fprint(w, "data: [DONE]\n\n")
_ = rc.Flush()
```

---

## 9. Testing & The Race Detector (Every Slice!)

Tests live next to code in `*_test.go` files. Use **table-driven tests**:

```go
func TestGreedySampler(t *testing.T) {
    tests := []struct {
        name   string
        logits []float32
        want   int
    }{
        {name: "picks max", logits: []float32{0.1, 2.5, 1.3}, want: 1},
        {name: "handles negatives", logits: []float32{-5.0, -1.0, -3.0}, want: 1},
    }
    for _, tc := range tests {
        t.Run(tc.name, func(t *testing.T) {
            got := SampleGreedy(tc.logits)
            if got != tc.want {
                t.Fatalf("got %d, want %d", got, tc.want)
            }
        })
    }
}
```

### Essential Commands You'll Run Every Day
```bash
go test -v ./...          # run all tests with verbose output
go test -race ./...       # run with Go's built-in data-race detector (CRITICAL for Slices 3-8!)
go test -bench=. ./...    # run performance benchmarks (Slice 8-9)
go vet ./...              # static analysis for common Go bugs
gofmt -w .                # auto-format all Go files to standard style
```
