# Walkthrough #2 (Slice 1): Walking Skeleton — Project Setup, HTTP Server & Sync Echo Completion

> **GitHub Issue:** [#2](https://github.com/Ravicha2/vLLM.go/issues/2) · **Type:** `HITL` (Review Checkpoint) · **Blocked by:** None

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| The OpenAI `/v1/completions` request/response JSON contract | `go mod init`, `cmd/` vs `pkg/` layout |
| Why serving engines expose `/health` probes | `net/http`, `http.NewServeMux` (Go 1.22+ method routing) |
| Clean error envelopes & graceful draining on shutdown | `encoding/json`, struct tags, `flag`, `signal.NotifyContext` |
| End-to-end API testing without opening real TCP sockets | Table-driven tests with `net/http/httptest` |

---

## Mental Model

Before adding batching, KV caches, or model math, build a **walking skeleton**: the smallest working HTTP server that accepts a real OpenAI-shaped completion request and returns a real OpenAI-shaped completion response.

```
curl POST /v1/completions ──▶ pkg/server (decode JSON, validate)
                                  │
                                  ▼
                          echo placeholder response
                                  │
curl ◀── 200 OK JSON ─────────────┘
```

Every later slice simply swaps out the internals behind `POST /v1/completions` without breaking this HTTP contract!

---

## Suggested Files to Create

```
go.mod
cmd/server/main.go        # Flags, signal handling, starts server
pkg/server/types.go       # OpenAI-compatible JSON request/response structs
pkg/server/server.go      # HTTP router, handlers, validation, JSON helpers
pkg/server/server_test.go # Table-driven httptest tests
```

---

## Step-by-Step Build Plan

### Step 1: Initialize the Go Module
From the repo root:
```bash
go mod init github.com/Ravicha2/vLLM.go
```
Check `go.mod`—it should have only `module` and `go 1.26` (zero external dependencies).

### Step 2: Define the OpenAI JSON Contract (`pkg/server/types.go`)
Model the request and response structs with JSON struct tags:

```go
package server

type CompletionRequest struct {
    Model     string `json:"model"`
    Prompt    string `json:"prompt"`
    MaxTokens int    `json:"max_tokens"`
}

type CompletionResponse struct {
    ID      string             `json:"id"`
    Object  string             `json:"object"`  // "text_completion"
    Created int64              `json:"created"` // Unix timestamp
    Model   string             `json:"model"`
    Choices []CompletionChoice `json:"choices"`
    Usage   Usage              `json:"usage"`
}

type CompletionChoice struct {
    Index        int    `json:"index"`
    Text         string `json:"text"`
    FinishReason string `json:"finish_reason"`
}

type Usage struct {
    PromptTokens     int `json:"prompt_tokens"`
    CompletionTokens int `json:"completion_tokens"`
    TotalTokens      int `json:"total_tokens"`
}

type ErrorResponse struct {
    Error ErrorDetail `json:"error"`
}

type ErrorDetail struct {
    Message string `json:"message"`
    Type    string `json:"type"`
}
```

### Step 3: Build the HTTP Server (`pkg/server/server.go`)
1. Create a `Server` struct holding a `*http.ServeMux` (and later an Engine).
2. Implement `New() *Server` registering:
   - `mux.HandleFunc("GET /health", s.handleHealth)` → returns `200 OK` with `{"status":"ok"}`.
   - `mux.HandleFunc("POST /v1/completions", s.handleCompletions)`.
3. Implement `ServeHTTP(w http.ResponseWriter, r *http.Request)` delegating to `s.mux.ServeHTTP(w, r)` so `*Server` satisfies `http.Handler` (super clean for `httptest`!).
4. In `handleCompletions`:
   - Decode the JSON body with `json.NewDecoder(r.Body).Decode(&req)`.
   - Validate: if JSON is invalid or `strings.TrimSpace(req.Prompt) == ""`, write `400 Bad Request` with `ErrorResponse`.
   - Default `req.Model` to `"vllm-go-toy"` if empty, and `req.MaxTokens` to `16` if `<= 0`.
   - For Slice 1, return a simple echo response like `"echo: " + req.Prompt` with `finish_reason: "stop"`.
5. Write a tiny helper `writeJSON(w http.ResponseWriter, status int, v any)` to avoid repeating header/encoding boilerplate.

### Step 4: Wire `cmd/server/main.go` with Graceful Shutdown
In Go, graceful shutdown uses `signal.NotifyContext` + `http.Server.Shutdown`:

```go
addr := flag.String("addr", ":8080", "HTTP listen address")
flag.Parse()

ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
defer stop()

srv := &http.Server{
    Addr:              *addr,
    Handler:           server.New(),
    ReadHeaderTimeout: 5 * time.Second,
}

go func() {
    log.Printf("vLLM.go listening on %s", *addr)
    if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
        log.Fatalf("server error: %v", err)
    }
}()

<-ctx.Done() // Blocks until Ctrl+C (SIGINT) or SIGTERM
shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
defer cancel()
_ = srv.Shutdown(shutdownCtx)
```

### Step 5: Write Table-Driven Tests (`pkg/server/server_test.go`)
Use `httptest.NewRecorder()` and `httptest.NewRequest(...)`—no network ports required!
Test at least:
- `GET /health` returns `200` and `{"status":"ok"}`.
- `POST /v1/completions` with valid JSON returns `200`, `object == "text_completion"`, non-empty `id`, and echoed text.
- `POST /v1/completions` with malformed JSON returns `400` and an `error.message`.
- `POST /v1/completions` with empty prompt returns `400`.

---

## Common Go Pitfalls to Watch Out For

1. **Always set `Content-Type` BEFORE `w.WriteHeader(status)`!** Once `WriteHeader` is called, modifying `w.Header()` is silently ignored.
2. **Don't ignore `err` on `json.NewDecoder(r.Body).Decode(&req)`**—and remember to `defer r.Body.Close()` in client code (server handlers close `r.Body` automatically, though closing is harmless).
3. **Exported struct fields for JSON**: `encoding/json` only sees **Capitalized** struct fields! If you write `prompt string`, it will always decode as `""`.

---

## Verify It Live

```bash
# 1. Run tests & vet
go test -v -race ./...
go vet ./...

# 2. Start the server in Terminal 1
go run ./cmd/server --addr :8080

# 3. Test in Terminal 2
curl -s http://localhost:8080/health
curl -s http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"toy","prompt":"hello world","max_tokens":8}'

# 4. Test invalid input (expect 400)
curl -i http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":""}'

# 5. Press Ctrl+C in Terminal 1 and confirm it exits cleanly!
```

---

## Reflection Questions (HITL Checkpoint)

1. Why did we make `*server.Server` implement `http.Handler` instead of registering routes on `http.DefaultServeMux`?
2. Why does `srv.Shutdown(shutdownCtx)` take a timeout context instead of closing immediately?
3. When you look at the OpenAI `CompletionResponse` schema, which fields will change once we add real tokenization and streaming in Slices 2–3?
