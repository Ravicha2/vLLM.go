# Model Serving Concepts (Plain-English Primer)

If you have never built an LLM serving engine before, start here. Every concept below maps **1-to-1** to a module you will build in `vLLM.go`.

---

## 1. What Makes LLM Serving Different from a Normal Web API?

A normal REST endpoint (like `GET /users/42`) takes ~5 ms, reads a small row from a database, and returns one JSON blob.

An LLM serving endpoint is completely different in **four ways**:

1. **Autoregressive loop**: Generating 100 tokens means running the model **100 times in a loop**, feeding each newly generated token back in as input for the next step.
2. **Stateful memory (KV Cache)**: To avoid recomputing the entire prompt on every single token, the model caches intermediate **Key (K)** and **Value (V)** tensors for every token already processed. That cache grows with every new token and can easily consume gigabytes of memory.
3. **Variable, unknown output length**: Request A might finish in 4 tokens; Request B might generate 800 tokens. You do not know ahead of time when a request will stop.
4. **Streaming latency matters**: Users don't want to stare at a blank screen for 15 seconds. They want the first word quickly and subsequent words steadily.

---

## 2. The Two Phases of Inference: Prefill vs. Decode

Every LLM request goes through two very different phases:

```
Prompt: "Explain Go channels simply"  (4 tokens)
         │
         ▼
┌─────────────────────────────────────────┐
│ PHASE 1: PREFILL (Prompt Processing)    │
│ • Processes ALL prompt tokens in 1 pass │
│ • Populates KV cache for tokens 0..3    │
│ • Produces the FIRST output token       │
│ • Compute-bound (big matrix multiplies) │
└─────────────────────────────────────────┘
         │  <── Time To First Token (TTFT) measured here!
         ▼
┌─────────────────────────────────────────┐
│ PHASE 2: DECODE (Token Generation)      │
│ • Processes 1 new token per iteration   │
│ • Appends 1 K/V slot to the KV cache    │
│ • Reads ALL prior K/V slots to attend   │
│ • Memory-bandwidth-bound                │
│ • Repeats until EOS / stop / max_tokens │
└─────────────────────────────────────────┘
            <── Time Per Output Token (TPOT) measured per step!
```

### The Core Metrics You Will Measure (Slice 8)
- **TTFT (Time To First Token)**: `first_token_time - request_arrival_time`. Dominated by queue wait + prefill time.
- **TPOT (Time Per Output Token)** / **ITL (Inter-Token Latency)**: Average time between consecutive output tokens during decode. Determines how smooth streaming feels.
- **Throughput (tok/s)**: Total output tokens generated per second across all concurrent users.

---

## 3. Sampling: Turning Logits into a Token (Slice 2)

At the end of each forward pass, the model does **not** output a word—it outputs a vector of raw scores called **logits**, one float per token in the vocabulary (e.g., 1,000 or 32,000 floats).

The **Sampler** turns those logits into a single integer token ID:

1. **Greedy (`temperature == 0`)**: Just pick `argmax(logits)` (the highest score). 100% deterministic.
2. **Temperature scaling (`T > 0`)**: Divide logits by `T` before softmax.
   - `T < 1.0` sharpens the distribution (more conservative / predictable).
   - `T > 1.0` flattens it (more creative / random).
3. **Softmax**: Convert logits $z_i$ to probabilities $p_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$ (subtracting $\max(z)$ prevents float overflow!).
4. **Top-K**: Keep only the `k` highest-probability tokens, zero out the rest, re-normalize.
5. **Top-P (Nucleus)**: Sort tokens descending by probability, keep the smallest prefix whose cumulative probability reaches `p` (e.g., `0.9`), re-normalize.
6. **Multinomial draw**: Sample one token ID using a seeded random number generator (`seed`).

---

## 4. Static Batching vs. Continuous Batching (Slice 4)

To keep hardware busy, servers batch multiple requests together.

### Naive Static Batching (The Problem)
Suppose you batch 3 requests together:
- Req A finishes after **3 tokens**
- Req B finishes after **10 tokens**
- Req C finishes after **5 tokens**

With static batching, Req A sits **idle for 7 steps** holding memory while waiting for Req B to finish, and Req D waiting in the queue cannot even start until Req B is completely done!

```
Static Batching (wasteful):
Step:   1  2  3  4  5  6  7  8  9  10 | 11 12 ...
Req A: [P][D][D][.][.][.][.][.][.][.] |  (wasted 7 slots!)
Req B: [P][D][D][D][D][D][D][D][D][D] |
Req C: [P][D][D][D][D][.][.][.][.][.] |  (wasted 5 slots!)
Req D: (stuck waiting until step 11!) | [P][D]...
```

### Continuous (Iteration-Level) Batching (The vLLM Way)
The **Scheduler** runs before **every single token step**:
- The instant Req A finishes at step 3, it is evicted and **Req D joins on step 4**!

```
Continuous Batching (vLLM):
Step:   1  2  3  4  5  6  7  8  9  10
Req A: [P][D][D] ✓
Req B: [P][D][D][D][D][D][D][D][D][D] ✓
Req C: [P][D][D][D][D] ✓
Req D:          [P][D][D][D][D] ✓     (started immediately at step 4!)
```

---

## 5. PagedAttention & Paged KV Cache (Slice 5)

This is the paper that made vLLM famous (*Kwon et al., SOSP 2023*).

### The Problem with Contiguous KV Cache
If a model supports `max_context = 2048` tokens, a naive engine allocates a contiguous array of size `2048` for every request—even if the request only uses 40 tokens! Over **60–80% of memory is wasted** on internal fragmentation and reserved future slots.

### The Operating Systems Solution: Virtual Memory Paging!
Just like an OS maps a process's contiguous virtual pages onto scattered physical RAM frames, **vLLM**:
1. Pre-allocates one big flat memory slab divided into fixed-size **Physical Blocks** (e.g., each block holds `block_size = 4` or `16` tokens of K and V).
2. Gives each sequence a **Block Table** mapping **Logical Block `0, 1, 2, ...` → Physical Block ID**.
3. Allocates a new physical block **only when the current block fills up**.
4. Immediately returns all physical blocks to the **Free List** when the sequence finishes.

```
Sequence 1 ("hello world how are you"):  block_size = 4 tokens
  Logical Block 0 (tokens 0..3) ──▶ Physical Block #7
  Logical Block 1 (tokens 4..4) ──▶ Physical Block #2   (3 slots left in block #2)

Sequence 2 ("go is great"):
  Logical Block 0 (tokens 0..2) ──▶ Physical Block #5

Physical KV Pool (flat []float32 slab):
  [ #0 free | #1 free | #2 Seq1-L1 | #3 free | #4 free | #5 Seq2-L0 | #6 free | #7 Seq1-L0 ]
```

Zero external fragmentation. Internal fragmentation is bounded to at most `block_size - 1` tokens on the very last block of a sequence!

---

## 6. Memory Pressure, Preemption & Chunked Prefill (Slice 6)

### What happens if all running sequences grow and Free Blocks hits 0?
Suppose you have 4 running sequences and 0 free physical blocks, and Sequence 1 needs a new block for its next token. If everyone waits for someone else to finish, the server **deadlocks**!

**Solution: Preemption (via Recomputation)**
1. Pick the **most recently admitted** running sequence (LIFO victim—least work lost so far, or easiest to retry).
2. **Free** all of its physical blocks immediately.
3. Mark it `Preempted`, reset its `computed_tokens = 0` (keeping its prompt + any already-generated tokens as its new prefix to recompute), and push it to the **front of the waiting queue**.
4. Now the remaining sequences have free blocks, finish quickly, and release their blocks—letting the preempted sequence resume cleanly!

### What happens if a 2,000-token prompt arrives while 3 users are streaming?
If you prefill all 2,000 tokens in one giant step, all 3 streaming users freeze for that entire prefill duration (a huge TPOT spike!).

**Solution: Chunked Prefill**
Set a per-iteration token budget (`max_num_batched_tokens`, e.g., `16` in our toy engine or `512` in production):
- Give each running decode sequence `1` token from the budget first.
- Spend the remaining budget on a **chunk** of the waiting prompt (e.g., tokens `0..12`, then `13..25`, ...).
- Streaming users never stall!

---

## 7. Automatic Prefix Caching (Slice 7)

In real apps (chatbots, coding agents, RAG), 90% of requests start with the **exact same system prompt** (e.g., 500–2,000 tokens of instructions).

Because KV cache blocks are fixed-size and causal (token `i`'s K/V depends **only** on tokens `0..i`), any two requests that start with the exact same tokens produce the **exact same K/V values** for every full shared block!

How Automatic Prefix Caching works:
1. When a logical block becomes **full** (`len == block_size`), compute a **chained hash**:
   ```
   block_hash[0] = Hash(seed=0,            tokens[0..B-1])
   block_hash[1] = Hash(block_hash[0],     tokens[B..2B-1])
   block_hash[k] = Hash(block_hash[k-1],   tokens[kB..(k+1)B-1])
   ```
   *(Chaining the parent hash guarantees that `[A, B, C, D]` at position 4 does NOT collide with `[A, B, C, D]` preceded by different tokens!)*
2. Store `hash -> physicalBlockID` in a cache table and track a **reference count (`refCount`)** per physical block.
3. When a new request arrives, hash its full prefix blocks:
   - **Cache Hit**: Point the new sequence's block table directly at the existing physical block, increment `refCount++`, and advance `computed_tokens += block_size` (**skipping prefill compute completely!**).
   - **Cache Miss**: Allocate a fresh physical block as usual.
4. **Safety (Copy-on-Write)**: Never share a partially filled tail block; only immutable full blocks are cached.
5. **LRU Eviction**: When a sequence finishes and a cached block's `refCount` drops to `0`, don't erase it yet—put it on an LRU evictor queue! If another request arrives soon, it gets a cache hit; if memory runs low, evict the oldest `refCount == 0` block first before preempting any active sequence.

---

## 8. How This Maps to Real vLLM

| Component in `vLLM.go` | Equivalent in Production vLLM (Python/C++) |
| --- | --- |
| `pkg/server` (`net/http` + SSE) | `vllm/entrypoints/openai/api_server.py` (FastAPI) |
| `pkg/engine` (Actor goroutine) | `AsyncLLMEngine` / `EngineCore` loop |
| `pkg/scheduler` | `vllm/v1/core/sched/scheduler.py` |
| `pkg/kvcache` (`BlockManager`) | `vllm/v1/core/kv_cache_manager.py` & `BlockPool` |
| `pkg/model` (`ModelRunner`) | `GPUModelRunner` + PagedAttention CUDA kernel |
| `pkg/sampler` | `vllm/v1/sample/sampler.py` |

Once you finish `vLLM.go`, you can open the real `vllm-project/vllm` repository and immediately recognize every core data structure and control loop.
