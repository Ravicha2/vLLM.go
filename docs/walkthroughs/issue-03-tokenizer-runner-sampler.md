# Walkthrough #3 (Slice 2): Tokenization, Toy Autoregressive Runner & Sampling Loop

> **GitHub Issue:** [#3](https://github.com/Ravicha2/vLLM.go/issues/3) · **Type:** `AFK` · **Blocked by:** [#2](https://github.com/Ravicha2/vLLM.go/issues/2)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Why models operate on integer token IDs, not strings | Defining small, clean Go interfaces (`Tokenizer`, `ModelRunner`) |
| Sequence lifecycle (`Waiting → Running → Finished`) & finish reasons | Enums via `iota`, value vs. pointer receivers |
| Prefill vs. Decode autoregressive generation loop | Slices, deterministic `math/rand/v2` (`rand.NewPCG`) |
| Logits → probabilities → Greedy / Temperature / Top-K / Top-P sampling | `math.Exp`, `slices.SortFunc`, pointer fields (`*float64`) for JSON defaults |

---

## Mental Model

In Slice 1, the server echoed strings. Now we replace that with a real **autoregressive token loop**:

```
"hello world"
   │  Tokenizer.Encode
   ▼
[42, 17] ──▶ Sequence (StateWaiting -> StateRunning)
               │
               ├── Step 0 (Prefill):  Runner.Forward([42, 17]) -> logits -> Sampler -> tok_0
               ├── Step 1 (Decode):   Runner.Forward([tok_0])  -> logits -> Sampler -> tok_1
               ├── Step 2 (Decode):   Runner.Forward([tok_1])  -> logits -> Sampler -> tok_2
               └── Stop when: len(output) == max_tokens OR tok == EOS OR stop string matched
               │
               ▼  Tokenizer.Decode(outputTokens)
         "generated text..."  + accurate usage.{prompt,completion,total}_tokens
```

---

## Suggested Packages & Files

```
pkg/tokenizer/
  tokenizer.go       # Tokenizer interface + SimpleTokenizer (fixed vocab + dynamic fallback or word/char vocab)
  tokenizer_test.go
pkg/sequence/
  sequence.go        # Sequence struct, State enum, FinishReason, SamplingParams
  sequence_test.go
pkg/sampler/
  sampler.go         # Sample(logits []float32, params SamplingParams, rng *rand.Rand) int
  sampler_test.go
pkg/model/
  runner.go          # ModelRunner interface + ToyModelRunner (deterministic logits + configurable delays)
  runner_test.go
```

---

## Step-by-Step Build Plan

### Step 1: Build `pkg/tokenizer`
Keep the tokenizer simple, deterministic, and 100% self-contained:
```go
type Tokenizer interface {
    Encode(text string) []int
    Decode(ids []int) string
    VocabSize() int
    EOSTokenID() int
}
```
**Recommended design for `SimpleTokenizer`:**
- Pre-populate a small English vocabulary (~64–128 common words/punctuation tokens, e.g., token `0 = "<eos>"`, `1 = "<unk>"`, plus words like `"the"`, `"go"`, `"server"`, `"batch"`, `"cache"`, `"token"`, `"kv"`, `"fast"`, `"is"`, `"a"`, `"model"`, `"."`, etc.).
- **Option A (fixed word vocab + unknown fallback)** or **Option B (word-level with dynamic vocab / ASCII byte-level fallback)**.
  - *Tip:* A **fixed built-in vocabulary of ~64 words + single-character fallback (ASCII 32..126)** is awesome because `VocabSize()` is fixed (say `256`), every English string round-trips losslessly, and `ToyModelRunner` always outputs real readable words!

### Step 2: Build `pkg/sequence`
Define the core domain object every later slice will pass around:
```go
type State int

const (
    StateWaiting State = iota
    StateRunning
    StatePreempted
    StateFinished
)

type FinishReason string

const (
    FinishNone   FinishReason = ""
    FinishLength FinishReason = "length"
    FinishStop   FinishReason = "stop"
    FinishAbort  FinishReason = "abort"
)

type SamplingParams struct {
    MaxTokens   int
    Temperature float64  // 0 = greedy
    TopK        int      // 0 = disabled
    TopP        float64  // 1.0 = disabled
    Seed        uint64
    Stop        []string
}
```
Give `Sequence` helper methods:
- `TotalTokens() int` (`len(PromptTokens) + len(OutputTokens)`)
- `AppendToken(id int)`
- `IsFinished() bool`
- `Finish(reason FinishReason)`

### Step 3: Build `pkg/sampler` (Pure Function!)
Make `Sample(logits []float32, params sequence.SamplingParams, rng *rand.Rand) (int, error)` completely pure and easy to test:
1. Validate `len(logits) > 0`.
2. **Greedy shortcut**: if `params.Temperature <= 0`, return `argmax(logits)` immediately (break ties by lowest token ID for determinism).
3. **Temperature scaling + Softmax**:
   - Compute `scaled[i] = float64(logits[i]) / params.Temperature`.
   - Subtract `maxVal` from every element **before** calling `math.Exp` (numerical stability!).
   - Normalize so probabilities sum to `1.0`.
4. **Top-K filtering**: if `params.TopK > 0 && params.TopK < len(probs)`, sort pairs `(tokenID, prob)` descending by `prob` and keep only the first `TopK`.
5. **Top-P (Nucleus) filtering**: if `params.TopP > 0 && params.TopP < 1.0`, keep the smallest prefix of sorted pairs whose cumulative probability `>= params.TopP` (always keep at least 1 token!).
6. **Re-normalize** remaining probabilities and sample using `u := rng.Float64()`.

### Step 4: Build `pkg/model` (`ModelRunner` & `ToyModelRunner`)
Define a narrow interface that will evolve cleanly in Slices 4, 5, and 9:
```go
type StepInput struct {
    SeqID     string
    Tokens    []int // full prompt on prefill, or [lastToken] on decode
    IsPrefill bool
}

type ModelRunner interface {
    Execute(inputs []StepInput) ([][]float32, error)
}
```
In `ToyModelRunner`:
- Sleep `prefillDelay` (e.g. `15ms`) if any input is prefill, or `decodeDelay` (e.g. `10ms`) for decode (set delays to `0` in unit tests so tests run in milliseconds!).
- Produce deterministic `logits []float32` of length `vocabSize` derived cleanly from the sequence's token history (for example, hash/mix the last token + position so it walks smoothly through readable vocabulary words and occasionally gives moderate probability to EOS or neighboring words).
- **Important:** Do NOT use randomness inside `ToyModelRunner`! Real LLMs are deterministic functions of their inputs; all randomness belongs in `Sampler`.

### Step 5: Wire into `POST /v1/completions`
- Add optional fields to `CompletionRequest`: `Temperature *float64`, `TopK int`, `TopP *float64`, `Seed *uint64`, `Stop []string`.
- Remember: use pointers (`*float64`, `*uint64`) so `"temperature": 0` is distinguishable from omitted `temperature`!
- Run the prefill + decode loop for the single request, check stop strings against decoded output text, and return accurate `Usage` counts and `FinishReason`.

---

## Common Go Pitfalls to Watch Out For

1. **Mutating the caller's `logits` slice**: Inside `Sampler`, allocate a working slice or copy before sorting/scaling so you don't corrupt `logits` if a caller inspects them.
2. **Numerical overflow in Softmax**: Calling `math.Exp(1000)` produces `+Inf`, turning softmax into `NaN`. Always subtract `maxLogit` first!
3. **JSON zero values**: If `Temperature` is `float64` (not `*float64`), omitting it in JSON silently sets it to `0.0` (greedy). Use `*float64` and default `nil` to `1.0` (or `0.0` if you document greedy as default—just be explicit!).
4. **`math/rand/v2` seeding**: `rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))` gives reproducible per-sequence sampling streams without touching global mutable state.

---

## Verify It Live

```bash
go test -v -race ./...

# Start server with visible simulated delays
go run ./cmd/server --prefill-delay 20ms --decode-delay 10ms

# Test deterministic greedy decoding (run twice — outputs must match identically!)
curl -s http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"go model serving","max_tokens":10,"temperature":0}'

# Test seeded sampling
curl -s http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"go model serving","max_tokens":10,"temperature":0.9,"top_k":5,"seed":42}'
```

---

## Reflection Questions

1. Why do real LLM serving engines keep `ModelRunner` completely deterministic and isolate all randomness inside `Sampler`?
2. Why does a stop string (like `"\n\n"` or `"END"`) have to be checked on decoded text rather than just matching a single token ID?
3. What happens if two concurrent requests hit your Slice 2 server right now? (Spoiler: they both call `ToyModelRunner` independently with no batching—which Slices 3 & 4 will transform!)
