# Walkthrough #7 (Slice 6): Memory Pressure, Preemption (Recomputation) & Chunked Prefill

> **GitHub Issue:** [#7](https://github.com/Ravicha2/vLLM.go/issues/7) · **Type:** `AFK` · **Blocked by:** [#6](https://github.com/Ravicha2/vLLM.go/issues/6)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Why dynamic KV growth can exhaust free blocks mid-batch | Explicit state-machine transitions (`Running ↔ Preempted/Waiting`) |
| Preemption via recomputation (LIFO victim selection) | Front-of-queue insertion & slice manipulation |
| Chunked Prefill (`max_num_batched_tokens`) protecting decode TPOT | Tracking cursor progress (`NumComputedTokens`) cleanly |
| Guarding against impossible requests (prompt > total KV capacity) | Stress & edge-case testing for livelock / deadlock prevention |

---

## Mental Model

Two real-world problems happen in production LLM servers once you have a fixed-size Paged KV Cache:

### Problem 1: KV Cache Exhaustion Mid-Decode → Preemption
Imagine `--num-blocks=4`, `--block-size=4`. Two requests (`SeqA`, `SeqB`) are running, each using 2 blocks (4/4 blocks used, **0 free**). Now `SeqA` needs a 3rd block for its next decode token!

```
Before Preemption (0 free blocks):
  Running: [SeqA (2 blocks), SeqB (2 blocks)]
  SeqA needs +1 block -> ErrOutOfBlocks!

Preempt LIFO victim (SeqB):
  1. BlockManager.Free("SeqB")       -> frees 2 blocks! (now 2 free)
  2. SeqB.State = StatePreempted
  3. SeqB.NumComputedTokens = 0      -> will recompute Prompt + OutputTokens so far!
  4. Push SeqB to FRONT of Waiting   -> resumes with priority as soon as blocks open!
  5. SeqA allocates its 3rd block and continues smoothly!
```

> **Wait—does the user lose tokens already streamed for `SeqB`?**
> **No!** `SeqB` keeps all `OutputTokens` it already generated. When `SeqB` resumes, its runner recomputes K/V for `append(PromptTokens, OutputTokens...)` and then continues generating the *next* new token seamlessly!

### Problem 2: Giant Prompt Stalling Streaming Users → Chunked Prefill
Suppose `SeqA` is streaming 1 token/step, and `SeqBig` arrives with a 32-token prompt while `--max-num-batched-tokens=8`:

```
Tick 1: [SeqA (1 decode tok)] + [SeqBig (prefill chunk tokens 0..6,  7 toks)]  = 8 tokens
Tick 2: [SeqA (1 decode tok)] + [SeqBig (prefill chunk tokens 7..13, 7 toks)]  = 8 tokens
Tick 3: [SeqA (1 decode tok)] + [SeqBig (prefill chunk tokens 14..20, 7 toks)] = 8 tokens
...
Tick 5: [SeqA (1 decode tok)] + [SeqBig (final chunk 28..31 -> emits first output token!)]
```
Notice `SeqA` **never stalls**—it gets a token on every single tick!

---

## Step-by-Step Build Plan

### Step 1: Add `NumComputedTokens` to `Sequence` (`pkg/sequence`)
Add a single integer cursor `NumComputedTokens int` to `Sequence`:
- `AllTokens() []int`: returns `PromptTokens` concatenated with `OutputTokens`.
- `NumUncomputedTokens() int`: `TotalTokens() - NumComputedTokens`.
- `IsPrefillComplete() bool`: `NumComputedTokens >= len(PromptTokens)`.
- Note: a sequence only **samples a new output token** on a step when `NumComputedTokens + chunkLen == TotalTokens()` (i.e., the final chunk of prefill or a normal 1-token decode step!).

### Step 2: Enforce Total Capacity Validation
Before admitting or accepting a request:
- If `bm.BlocksNeeded(len(seq.PromptTokens)) > bm.TotalBlocks()`, reject immediately with a clear `400 Bad Request` error (`prompt exceeds total KV cache capacity`). Never let an impossible prompt sit in `waiting` forever!

### Step 3: Upgrade `Scheduler.Schedule()` (`pkg/scheduler`)
Add `MaxNumBatchedTokens int` to `scheduler.Config` (default `16`).
Structure `Schedule()` in **two clear phases** (just like real vLLM!):

**Phase A — Schedule already-`Running` sequences first (protect decode latency):**
1. Iterate through `s.running` (oldest first).
2. Determine `numNewTokens` for this sequence:
   - If still prefilling/recomputing: `min(seq.NumUncomputedTokens(), remainingTokenBudget)`.
   - If decoding: `1` (if `remainingTokenBudget >= 1`).
3. Ensure KV blocks exist for `seq.NumComputedTokens + numNewTokens`:
   - While `!bm.CanAppendUpTo(seq.ID, seq.NumComputedTokens + numNewTokens)`:
     - If there is another running sequence after the current one (a LIFO victim at `s.running[len(s.running)-1]`):
       - **Preempt** the victim: `bm.Free(victim.ID)`, `victim.State = StatePreempted`, `victim.NumComputedTokens = 0`, push `victim` to the **front** of `s.waiting`!
     - Else (this sequence is the *only* running sequence and still can't fit): mark it `FinishLength` (context/KV limit reached) or preempt cleanly and break.
4. Allocate needed blocks, subtract `numNewTokens` from `remainingTokenBudget`, add `(seq, startPos=seq.NumComputedTokens, numTokens=numNewTokens)` to `ScheduledBatch`.

**Phase B — Admit `Waiting` sequences (if no preemption happened this tick & budget remains):**
1. Peek `seq := s.waiting[0]`.
2. Stop if `len(s.running) >= MaxNumSeqs` or `remainingTokenBudget <= 0`.
3. Compute `chunkLen := min(seq.NumUncomputedTokens(), remainingTokenBudget)`.
4. Check `bm.CanAllocate(seq.NumComputedTokens + chunkLen)` (allocating blocks incrementally as chunks progress, or full prompt blocks up front—incremental chunk allocation is even cleaner and lets chunked prefill start immediately!).
5. If it fits: pop from `waiting`, allocate blocks, set `StateRunning`, add to `running` and `ScheduledBatch`, subtract `chunkLen` from `remainingTokenBudget`.
6. If it doesn't fit (out of blocks): stop admitting (`break`) to preserve FCFS fairness.

### Step 4: Update `Engine` Step Execution
For each scheduled item `(seq, startPos, numTokens)`:
1. Pass `tokens = seq.AllTokens()[startPos : startPos+numTokens]` and `StartPos = startPos` to `runner.Execute(...)`.
2. Advance `seq.NumComputedTokens += numTokens`.
3. **Only sample a next token** if `seq.NumComputedTokens == seq.TotalTokens()`! (Intermediate prefill chunks populate the KV cache without emitting an output token yet.)

### Step 5: Write Targeted Stress Tests
1. **Preemption recovery test**: Configure `numBlocks = 4, blockSize = 4, maxNumSeqs = 2`. Submit two requests that each need 3 blocks total (`prompt 4 tokens + max_tokens 8`). Assert:
   - Preemption counter `>= 1`.
   - **Both** requests finish with `finish_reason: "length"` and the exact expected token counts!
   - `bm.Stats().UsedBlocks == 0` at the end.
2. **Oversized prompt test**: Prompt needing 10 blocks when `numBlocks = 4` returns `400` immediately.
3. **Chunked prefill test**: With `maxNumBatchedTokens = 4`, submit an active decode sequence + a 12-token prompt. Assert the decode sequence receives a token on every single tick while the long prompt advances `0 → 3 → 6 → 9 → 12`.

---

## Common Go Pitfalls to Watch Out For

1. **Infinite preemption ping-pong (thrashing)**: Never admit new waiting sequences in Phase B on the same tick that Phase A preempted a sequence! Otherwise you'd preempt SeqB and immediately re-admit SeqB in a loop.
2. **Off-by-one when recomputing a preempted sequence**: When `SeqB` had 4 prompt tokens and already emitted 3 output tokens before preemption, `SeqB.TotalTokens() == 7`. Resetting `NumComputedTokens = 0` means recomputation processes all 7 tokens, then resumes emitting token #4 (so `len(OutputTokens)` still counts toward `max_tokens` accurately!).
3. **Mutating `s.running` while iterating over it**: Build a `nextRunning` slice or use a clean index loop carefully when popping from the tail during LIFO preemption.

---

## Verify It Live

```bash
go test -v -race ./...

# Force preemption by giving a tiny KV pool (--num-blocks 5 --block-size 4)
go run ./cmd/server --num-blocks 5 --block-size 4 --max-num-seqs 3 --max-num-batched-tokens 8 --decode-delay 100ms

# Fire 3 concurrent requests in parallel and watch server logs show PREEMPT -> RESUME -> DONE!
for i in 1 2 3; do
  curl -s http://localhost:8080/v1/completions \
    -d '{"prompt":"one two three four","max_tokens":10,"temperature":0}' &
done
wait
```

---

## Reflection Questions

1. Why does real vLLM support **two** preemption modes (Recomputation vs. Swapping KV blocks to CPU RAM), and when is recomputation actually *faster* than swapping?
2. Why does Phase A schedule running decode sequences *before* Phase B admits waiting prefills?
3. What happens if `max_num_batched_tokens < max_num_seqs`? Should configuration validation prevent that or warn?
