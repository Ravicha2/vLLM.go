# Walkthrough #10 (Slice 9 — Stretch): Real Pure-Go Tiny Transformer Runner (`stories260K`)

> **GitHub Issue:** [#10](https://github.com/Ravicha2/vLLM.go/issues/10) · **Type:** `HITL` (Optional Stretch Capstone) · **Blocked by:** [#6](https://github.com/Ravicha2/vLLM.go/issues/6)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| How a real Transformer reads & writes a Paged KV Cache | Binary checkpoint parsing (`encoding/binary`, `math.Float32frombits`) |
| Exact Llama architecture: RMSNorm, RoPE, GQA/MHA, SwiGLU | Tight inner loops, zero-allocation scratch buffers, `go test -bench` |
| Proving `ModelRunner` decouples serving from model math | Swapping implementations via a Go interface with zero scheduler changes |

---

## Mental Model

In Slices 1–8, `ToyModelRunner` generated synthetic logits so you could focus purely on serving systems.

Now for the ultimate proof of your architecture: implement **a real Llama-architecture Transformer in ~200 lines of pure Go** that loads Andrej Karpathy's tiny [`llama2.c` `stories260K.bin`](https://huggingface.co/karpathy/tinyllamas) (~1 MB weights!) and **writes/reads its real K and V tensors straight into your Slice 5 Paged KV Cache**!

```
                     UNCHANGED from Slices 1–8!
  [HTTP/SSE] ─▶ [Engine] ─▶ [Scheduler] ─▶ [Paged KV BlockManager]
                                                   ▲
                                                   │ KeySlot(physBlock, slot)
                                                   │ ValueSlot(physBlock, slot)
                                                   ▼
                                     [TinyTransformerRunner]  <-- ONLY new component!
                                      • Token Embedding lookup
                                      • N layers:
                                          1. RMSNorm
                                          2. Q, K, V matmul + RoPE
                                          3. Store K, V into Paged KV Cache!
                                          4. Attend Q over ALL prior K, V via BlockTable!
                                          5. Output projection + residual
                                          6. RMSNorm + SwiGLU FFN + residual
                                      • Final RMSNorm + Classifier matmul -> logits!
```

Zero changes to `pkg/server`, `pkg/engine`, `pkg/scheduler`, `pkg/sampler`, or `pkg/kvcache`!

---

## Suggested Files

```
pkg/model/
  tiny_llama_loader.go    # Binary header + float32 weights loader + tiny BPE tokenizer loader
  tiny_llama_math.go      # Pure-Go RMSNorm, MatMul, Softmax, RoPE, SiLU/SwiGLU
  tiny_llama_runner.go    # TinyTransformerRunner implementing ModelRunner over Paged KV Cache
  tiny_llama_test.go      # Math unit tests + synthetic tiny in-memory checkpoint forward-pass test + benchmark
```

---

## Step-by-Step Build Plan

### Step 1: Understand the `llama2.c` Checkpoint Binary Format
A `llama2.c` `.bin` file is delightfully simple—just 7 little-endian `int32` header values followed by contiguous `float32` weight arrays:
```go
type LlamaConfig struct {
    Dim        int32 // transformer dimension (e.g., 64 for stories260K)
    HiddenDim  int32 // FFN hidden dimension (e.g., 172)
    NLayers    int32 // number of layers (e.g., 5)
    NHeads     int32 // number of query heads (e.g., 8)
    NKVHeads   int32 // number of KV heads (e.g., 4 — Grouped-Query Attention!)
    VocabSize  int32 // vocabulary size (e.g., 512; negative means unshared classifier weights)
    SeqLen     int32 // max sequence length (e.g., 512)
}
```
Notice how `kvDim` per layer is `(Dim / NHeads) * NKVHeads`, so across all `NLayers` layers, each token needs `NLayers * kvDim` floats for `K` and `NLayers * kvDim` floats for `V`! Your Slice 5 `KVStore` already supports any `kvDim` you configure!

### Step 2: Implement the 5 Math Primitives (`pkg/model/tiny_llama_math.go`)
Each is 5–15 lines of crystal-clear Go:
1. `rmsNorm(out, x, weight []float32)` — divide by $\sqrt{\frac{1}{d}\sum x_i^2 + 10^{-5}}$ and multiply by `weight`.
2. `matMul(out, x, w []float32, n, d int)` — `out[i] = dot(w[i*n : (i+1)*n], x)`.
3. `softmax(x []float32)` — subtract max, `exp`, divide by sum.
4. `applyRoPE(q, k []float32, pos, dim, kvDim, headSize int)` — rotate pairs `(x[i], x[i+1])` by angle `pos / 10000^(headDim/headSize)`.
5. `silu(x float32) float32` — `x / (1 + exp(-x))` for SwiGLU: `silu(hb[i]) * hb2[i]`.

### Step 3: Implement Paged Attention inside `TinyTransformerRunner`
For each layer `l` and each token at position `pos`:
1. Compute `q`, `k`, `v` via `matMul` and apply `RoPE` to `q` and `k`.
2. **Write `k` and `v` into the Paged KV Cache**:
   ```go
   physBlock := input.BlockTable[pos/blockSize]
   slot := pos % blockSize
   layerOffset := l * kvDim
   copy(kvStore.KeySlot(physBlock, slot)[layerOffset:layerOffset+kvDim], k)
   copy(kvStore.ValueSlot(physBlock, slot)[layerOffset:layerOffset+kvDim], v)
   ```
3. **Read ALL prior K and V (`t = 0..pos`) through the BlockTable**:
   ```go
   for t := 0; t <= pos; t++ {
       pb := input.BlockTable[t/blockSize]
       sl := t % blockSize
       kPast := kvStore.KeySlot(pb, sl)[layerOffset+kvHeadOffset : ...]
       score := dot(qHead, kPast) / sqrtHeadSize
       att[t] = score
   }
   softmax(att[:pos+1])
   // Weighted sum over kvStore.ValueSlot(pb, sl) for t = 0..pos!
   ```
Look at that loop—that is **literally PagedAttention** in 15 lines of readable Go!

### Step 4: Wire `--runner=tiny-llama` in `cmd/server/main.go`
Add CLI flags:
- `--runner` (`"toy"` or `"tiny-llama"`, default `"toy"`)
- `--weights` (path to `.bin` checkpoint)
- `--tokenizer` (path to `tok512.bin`)

### Step 5: Self-Contained Unit Tests (Zero Downloads Required!)
Write a helper in `tiny_llama_test.go` that constructs a **tiny synthetic `LlamaConfig` (`Dim: 8, HiddenDim: 16, NLayers: 2, NHeads: 2, NKVHeads: 2, VocabSize: 16, SeqLen: 32`)** in memory:
- Verify `rmsNorm`, `softmax`, `matMul`, and `applyRoPE` against hand-computed values.
- Verify a multi-step prefill + decode forward pass through `TinyTransformerRunner` + `BlockManager` produces identical logits whether run with contiguous blocks `[0, 1, 2]` or scattered physical blocks `[7, 2, 5]`! *(That's the ultimate proof that PagedAttention is mathematically invariant to physical block layout!)*

---

## Common Go Pitfalls to Watch Out For

1. **Allocating scratch buffers on every token step**: Pre-allocate reusable buffers (`x`, `xb`, `q`, `k`, `v`, `hb`, `hb2`, `att`, `logits`) on the runner struct so Go's garbage collector isn't pressured during decode loops!
2. **Signed vs. unsigned `VocabSize`**: In `llama2.c`, if `VocabSize < 0`, the real vocab size is `-VocabSize` and the final classifier weights (`wcls`) are stored separately at the end of the file; if `VocabSize > 0`, `wcls` is weight-tied (shared) with `tokenEmbeddingTable`.
3. **Forgetting `math.Sqrt(float64(headSize))` scaling**: Omitting $1/\sqrt{d_k}$ causes attention scores to explode and collapse softmax into one-hot noise.

---

## Verify It Live (Optional Real Weights Test)

```bash
# Always passes offline with synthetic fixture:
go test -v -race ./pkg/model/...
go test -bench=BenchmarkTinyLlama -benchmem ./pkg/model/...

# Optional: download the ~1 MB stories260K model to weights/ (gitignored!)
mkdir -p weights
curl -L https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin -o weights/stories260K.bin
curl -L https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin -o weights/tok512.bin

# Run your Go vLLM server with a REAL neural network!
go run ./cmd/server --runner=tiny-llama --weights=weights/stories260K.bin --tokenizer=weights/tok512.bin --num-blocks=64 --block-size=8

curl -N http://localhost:8080/v1/completions \
  -d '{"prompt":"Once upon a time","max_tokens":60,"temperature":0.7,"stream":true}'
```

---

## Reflection Questions (HITL Capstone)

1. Notice that swapping `ToyModelRunner` for `TinyTransformerRunner` required **zero changes** to `Scheduler`, `Engine`, `BlockManager`, `PrefixCache`, or `Server`. What does that say about the interface boundary you designed?
2. When you benchmarked `TinyTransformerRunner`, where did most of the CPU time go (`matMul` vs. paged attention loop vs. allocations)?
3. How would real vLLM parallelize that same `matMul` and PagedAttention loop across a GPU?
