# Walkthrough #8 (Slice 7): Automatic Prefix Caching (Shared KV Blocks & Ref-Counting)

> **GitHub Issue:** [#8](https://github.com/Ravicha2/vLLM.go/issues/8) · **Type:** `AFK` · **Blocked by:** [#6](https://github.com/Ravicha2/vLLM.go/issues/6) *(recommended after [#7](https://github.com/Ravicha2/vLLM.go/issues/7))*

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Why causal attention makes full prefix KV blocks reusable | Chained content hashing (`hash/fnv` or `crypto/sha256`) |
| Reference-counted physical blocks & Copy-on-Write safety | Struct-based block metadata (`PhysicalBlock`) |
| LRU eviction of zero-ref cached blocks before preemption | Doubly-linked list (`container/list`) + map for $O(1)$ LRU |
| Skipping redundant prefill steps on prefix cache hits | Measuring cache hit rates & proving zero KV corruption |

---

## Mental Model

Suppose two users send chat requests with the **same 8-token system prompt** (`block_size = 4`):

- Request 1: `[sys0 sys1 sys2 sys3] [sys4 sys5 sys6 sys7] [userA0 userA1]`
- Request 2: `[sys0 sys1 sys2 sys3] [sys4 sys5 sys6 sys7] [userB0 userB1]`

```
Chained Block Hashes:
  H0 = Hash(parent=0,  [sys0, sys1, sys2, sys3])  ──▶ Physical Block #0 (refCount = 2!)
  H1 = Hash(parent=H0, [sys4, sys5, sys6, sys7])  ──▶ Physical Block #1 (refCount = 2!)

Block Tables:
  Req 1: [ #0 (shared), #1 (shared), #2 (private partial tail: userA0, userA1) ]
  Req 2: [ #0 (shared), #1 (shared), #3 (private partial tail: userB0, userB1) ]
           ▲            ▲
           └── Req 2 skips prefill for tokens 0..7! Starts at NumComputedTokens = 8!
```

**Three Critical Safety Rules:**
1. **Hash ONLY full blocks** (`len(tokens) == blockSize`). Partial tail blocks are still being written to and are never shared (automatic Copy-on-Write safety!).
2. **Chain the parent hash**: `H_k = Hash(H_{k-1}, blockTokens)`. That way `[the, cat, sat, on]` after prefix `X` gets a *different* hash than `[the, cat, sat, on]` after prefix `Y`.
3. **Evict `refCount == 0` cached blocks in LRU order** whenever `freeBlocks` is empty, so prefix caching **never** steals usable KV capacity from active requests!

---

## Suggested Changes

```
pkg/kvcache/
  hash.go            # ComputeBlockHash(parentHash uint64, tokens []int) uint64
  lru.go             # Small O(1) LRU queue using Go's stdlib container/list
  block_manager.go   # Upgrade free list + add refCount, hashToBlock, evictor, MatchPrefix()
  prefix_test.go     # Chained hash tests, refCount lifecycle, LRU eviction, zero-corruption tests
pkg/scheduler/
  scheduler.go       # Call MatchPrefix on admission & advance seq.NumComputedTokens!
```

---

## Step-by-Step Build Plan

### Step 1: Chained Block Hashing (`pkg/kvcache/hash.go`)
Use Go's stdlib `hash/fnv` (`fnv.New64a()`) + `encoding/binary` (fast, zero external deps):
```go
func ComputeBlockHash(parentHash uint64, tokens []int) uint64 {
    h := fnv.New64a()
    var buf [8]byte
    binary.LittleEndian.PutUint64(buf[:], parentHash)
    _, _ = h.Write(buf[:])
    for _, tok := range tokens {
        binary.LittleEndian.PutUint64(buf[:], uint64(tok))
        _, _ = h.Write(buf[:])
    }
    return h.Sum64()
}
```

### Step 2: Upgrade Block Metadata inside `BlockManager`
Instead of tracking blocks only as bare `int` IDs, maintain a slice `blocks []PhysicalBlock` indexed by `blockID`:
```go
type PhysicalBlock struct {
    ID        int
    RefCount  int
    Hash      uint64 // 0 if uncached / partial
    HasHash   bool
}
```
And maintain **three** structures:
1. `freeBlocks []int` — completely unhashed free blocks (`RefCount == 0, HasHash == false`).
2. `hashToBlock map[uint64]int` — maps content hash → `blockID` (for blocks with `HasHash == true`).
3. `evictor *LRUQueue` — holds cached blocks whose `RefCount == 0` (available for instant cache-hit resurrection OR LRU eviction if we need a fresh block!).

**Total available blocks for new allocations** is now:
`AvailableBlocks() = len(freeBlocks) + evictor.Len()`!

### Step 3: Block Lifecycle State Transitions
Trace every transition carefully:
- **Allocate fresh block (`popFreeOrEvict`)**:
  1. If `len(freeBlocks) > 0`: pop from `freeBlocks`, set `RefCount = 1`.
  2. Else if `evictor.Len() > 0`: pop LRU `blockID` from `evictor`, delete its old `Hash` from `hashToBlock`, clear `HasHash = false`, set `RefCount = 1`!
  3. Else: return `ErrOutOfBlocks`.
- **MatchPrefix (`MatchPrefix(seqID string, promptTokens []int) (matchedTokens int)`)**:
  - Walk full blocks `b = 0, 1, ...` (`(b+1)*blockSize <= len(promptTokens)`), chaining `h = ComputeBlockHash(h, blockTokens)`.
  - Look up `blockID, ok := bm.hashToBlock[h]`.
  - On **miss**: stop immediately! (Because causal attention depends on all previous blocks, you cannot match block `k+1` if block `k` missed!)
  - On **hit**:
    - If `blocks[blockID].RefCount == 0`, remove `blockID` from `evictor` (resurrect it!).
    - Increment `blocks[blockID].RefCount++`.
    - Append `blockID` to `bm.blockTables[seqID]`.
    - Increment `prefixHits++` and `matchedTokens += blockSize`.
  - *(Edge case!)* If the **entire** prompt matches cached blocks (`matchedTokens == len(promptTokens)`), keep at least 1 token uncomputed (or step back 1 block / recompute last token) so the model still produces logits for the first output token! That's a famous subtle detail in real vLLM too!
- **Register completed blocks (`SealFullBlocks(seqID string, tokens []int)`)**:
  - After a sequence finishes computing tokens that fill a logical block, compute its chained hash and register `hashToBlock[h] = blockID` (if not already present).
- **Free (`Free(seqID string)`)**:
  - For each `blockID` in `bm.blockTables[seqID]`:
    - Decrement `blocks[blockID].RefCount--`.
    - If `RefCount == 0`:
      - If `HasHash`: push `blockID` to `evictor` (stays cached for future hits!).
      - Else: push `blockID` back to `freeBlocks`.

### Step 4: Wire into `Scheduler` & `--enable-prefix-cache`
- When admitting a waiting sequence (with `NumComputedTokens == 0`), if prefix caching is enabled:
  - Call `matched := bm.MatchPrefix(seq.ID, seq.PromptTokens)`.
  - Set `seq.NumComputedTokens = matched`!
  - Now the Scheduler only allocates blocks and runs prefill for `seq.PromptTokens[matched:]`!
- After `runner.Execute(...)` finishes a step, call `bm.SealFullBlocks(seq.ID, seq.AllTokens()[:seq.NumComputedTokens])`.
- Add CLI flag `--enable-prefix-cache` (default `true`).

### Step 5: Write Rigorous Tests (`pkg/kvcache/prefix_test.go`)
Test every invariant:
1. **Shared physical IDs**: Two sequences with identical 8-token prefix (`blockSize=4`) have `table1[0] == table2[0]` and `table1[1] == table2[1]`, and `refCount == 2`, while their differing block `2` has different physical IDs.
2. **Chained hash safety**: `[A, B, C, D, X, Y, Z, W]` vs `[E, F, G, H, X, Y, Z, W]` share **0** blocks.
3. **LRU eviction**: Fill cache with `PrefixA` (freed → `evictor`), then `PrefixB` (freed → `evictor`), then exhaust free blocks; assert `PrefixA` is evicted *before* `PrefixB`.
4. **Conservation invariant**: Every physical block `0..numBlocks-1` is in **exactly one** state: `RefCount > 0`, OR in `freeBlocks`, OR in `evictor`!
5. **End-to-end determinism**: Same prompt run twice with `--enable-prefix-cache=true` produces **byte-for-byte identical output** as `--enable-prefix-cache=false`, with `prefix_cache_hits > 0` on the second request!

---

## Common Go Pitfalls to Watch Out For

1. **Full-prompt cache hit returning 0 tokens to compute**: If `promptTokens` is length `8` (`blockSize=4`) and all `8` tokens hit cache, `NumUncomputedTokens()` would be `0` and the runner wouldn't run to produce the first token's logits! Fix: cap `matchedTokens` at most `len(promptTokens) - 1` (rounded down to a full block boundary, i.e., if `matchedTokens == len(promptTokens)`, stop 1 block earlier so the last block runs and produces logits).
2. **Duplicate hash collision on eviction/re-seal**: If two concurrent requests compute the same prefix block simultaneously (before either sealed it), both produce valid identical K/V blocks. In `SealFullBlocks`, if `hashToBlock[h]` already exists, simply leave the existing mapping and keep the duplicate block unhashed (`HasHash = false`) so it returns cleanly to `freeBlocks` on free!
3. **Type assertions with `container/list`**: `elem.Value.(int)`—wrap `container/list` in a tiny typed `LRUQueue` struct so the rest of your code never touches `any`.

---

## Verify It Live

```bash
go test -v -race ./...

# Start server with slow prefill (300ms) so cache hits feel dramatically faster!
go run ./cmd/server --enable-prefix-cache=true --block-size=4 --prefill-delay=300ms --decode-delay=10ms

# Request 1 (cold cache — pays full prefill):
time curl -s http://localhost:8080/v1/completions \
  -d '{"prompt":"you are a helpful go assistant answer clearly about channels","max_tokens":5,"temperature":0}'

# Request 2 (same 8-token prefix, different question — hits prefix cache!):
time curl -s http://localhost:8080/v1/completions \
  -d '{"prompt":"you are a helpful go assistant answer clearly about slices","max_tokens":5,"temperature":0}'
```

---

## Reflection Questions

1. Why can't we reuse Block #1 if Block #0 was a cache miss—even if Block #1 has the exact same tokens?
2. Why does vLLM only cache **full** blocks and never partially filled tail blocks?
3. What happens if you keep `refCount == 0` blocks in `evictor` instead of immediately freeing them? How does that impact effective KV capacity?
