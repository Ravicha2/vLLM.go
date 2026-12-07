# Walkthrough #6 (Slice 5): Paged KV Cache & Block Table (PagedAttention Core)

> **GitHub Issue:** [#6](https://github.com/Ravicha2/vLLM.go/issues/6) · **Type:** `HITL` (Core Memory Design Checkpoint) · **Blocked by:** [#5](https://github.com/Ravicha2/vLLM.go/issues/5)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Why contiguous KV caches waste 60–80% of memory | Pre-allocated flat `[]float32` slabs & offset arithmetic |
| Physical KV blocks + per-sequence Logical→Physical Block Tables | Free lists, maps (`map[string][]int`), slice ownership |
| On-demand block allocation across `block_size` boundaries | Sentinel errors (`var ErrOutOfBlocks = errors.New(...)`) |
| Admission control & leak-free block reclamation | Property / invariant testing (conservation of blocks) |

---

## Mental Model

This is vLLM's crown jewel: **virtual memory paging for KV caches**.

Suppose `--num-blocks=8`, `--block-size=4`, and `kvDim=8` (each token stores 8 floats for `K` and 8 floats for `V`):

```
Physical KV Slab (one flat []float32 of length: numBlocks * 2 * blockSize * kvDim):
┌─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐
│ Block 0 │ Block 1 │ Block 2 │ Block 3 │ Block 4 │ Block 5 │ Block 6 │ Block 7 │
│ SeqA L0 │ SeqB L0 │ SeqA L1 │  FREE   │  FREE   │  FREE   │  FREE   │  FREE   │
└─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘

Block Tables:
  SeqA (6 tokens -> needs ceil(6/4) = 2 blocks):  [0, 2]
  SeqB (3 tokens -> needs ceil(3/4) = 1 block):   [1]

Where does Token #5 of SeqA live in physical memory?
  logicalBlock  = 5 / 4 = 1
  slotInBlock   = 5 % 4 = 1
  physicalBlock = blockTable["SeqA"][1] = 2
  -> Physical Block #2, Slot #1!
```

When SeqA generates Token #6 and Token #7, it reuses slots 2 and 3 of Block #2 (0 new blocks allocated!).
When SeqA generates Token #8 (`8 % 4 == 0`), `BlockManager.AppendSlot("SeqA")` pops a fresh block (`Block #3`) from the free list and appends `3` to SeqA's block table → `[0, 2, 3]`.
When SeqA finishes or aborts, `BlockManager.Free("SeqA")` returns `[0, 2, 3]` straight back to the free list!

---

## Suggested Packages & Files

```
pkg/kvcache/
  store.go           # Physical KVStore (flat []float32 slab + ReadK/WriteK/ReadV/WriteV helpers)
  block_manager.go   # BlockManager (free list, blockTables map, Allocate, AppendSlot, Free, Stats)
  kvcache_test.go    # Conservation invariants, addressing math, out-of-blocks, randomized fuzz-like test
```

---

## Step-by-Step Build Plan

### Step 1: Build the Physical Tensor Slab (`pkg/kvcache/store.go`)
Make K/V storage concrete and real using a flat `[]float32` slice:
```go
type KVStore struct {
    numBlocks int
    blockSize int
    kvDim     int
    // Layout: [blockID][isV (0=K, 1=V)][slot][dim]
    data []float32
}
```
Helper to compute the slice window for a physical `(blockID, slot)`:
```go
func (s *KVStore) offset(blockID, isV, slot int) int {
    blockStride := 2 * s.blockSize * s.kvDim
    kvStride := s.blockSize * s.kvDim
    return blockID*blockStride + isV*kvStride + slot*s.kvDim
}

func (s *KVStore) KeySlot(blockID, slot int) []float32 {
    start := s.offset(blockID, 0, slot)
    return s.data[start : start+s.kvDim]
}

func (s *KVStore) ValueSlot(blockID, slot int) []float32 {
    start := s.offset(blockID, 1, slot)
    return s.data[start : start+s.kvDim]
}
```
Notice how clean Go sub-slicing is: `KeySlot` returns a zero-allocation view directly into the backing slab!

### Step 2: Build `BlockManager` (`pkg/kvcache/block_manager.go`)
```go
var ErrOutOfBlocks = errors.New("kvcache: out of free physical blocks")

type BlockManager struct {
    numBlocks   int
    blockSize   int
    freeBlocks  []int            // stack/pool of available physical block IDs
    blockTables map[string][]int // seqID -> logical-to-physical block IDs
    store       *KVStore
}
```
Implement these clean methods:
- `BlocksNeeded(numTokens int) int`: `(numTokens + bm.blockSize - 1) / bm.blockSize` (ceiling division!).
- `CanAllocate(numTokens int) bool`: `len(bm.freeBlocks) >= bm.BlocksNeeded(numTokens)`.
- `Allocate(seqID string, numTokens int) ([]int, error)`: pops `BlocksNeeded(numTokens)` blocks (returning `ErrOutOfBlocks` without mutating state if insufficient!), stores them in `bm.blockTables[seqID]`.
- `CanAppendSlot(seqID string, newTotalTokens int) bool`: checks if `BlocksNeeded(newTotalTokens) > len(bm.blockTables[seqID])`, and if so whether `len(bm.freeBlocks) >= 1`.
- `AppendSlot(seqID string, newTotalTokens int) error`: allocates 1 new physical block only when crossing a `blockSize` boundary.
- `Free(seqID string)`: returns all physical blocks in `bm.blockTables[seqID]` back to `bm.freeBlocks` and deletes `seqID` from the map.
- `BlockTable(seqID string) []int`: returns `slices.Clone(bm.blockTables[seqID])`.
- `Stats() Stats`: returns `{TotalBlocks, UsedBlocks, FreeBlocks, Utilization}`.

### Step 3: Wire Block Tables into `ToyModelRunner`
Update `StepInput` so it carries `BlockTable []int` and `StartPos int` (the token position offset in the sequence):
- For each input token at `pos = StartPos + i`:
  - Compute `physBlock := input.BlockTable[pos/blockSize]` and `slot := pos % blockSize`.
  - Write deterministic float32 K and V vectors into `kvStore.KeySlot(physBlock, slot)` and `kvStore.ValueSlot(physBlock, slot)`.
  - Compute a lightweight dot-product / attention-like summary over all prior positions `0..pos` by reading back from `kvStore.KeySlot` / `ValueSlot` via `input.BlockTable`!
- This proves your paged addressing actually works—if two sequences accidentally mapped to the same physical block, their K/V values would collide and tests would catch it immediately!

### Step 4: Integrate `BlockManager` with `Scheduler` & `Engine`
- Before admitting a waiting sequence: check `bm.CanAllocate(len(seq.PromptTokens))` and call `bm.Allocate(seq.ID, len(seq.PromptTokens))`.
- Before running a decode step for a running sequence: call `bm.AppendSlot(seq.ID, seq.TotalTokens())`.
  - *(Note: In Slice 5, if `ErrOutOfBlocks` happens mid-decode, you can abort/fail the newest sequence cleanly or log it—Slice 6 upgrades that to full preemption + recovery!)*
- Whenever a sequence finishes or aborts: **always** call `bm.Free(seq.ID)`!
- Add CLI flags `--num-blocks` (default `32`) and `--block-size` (default `4`).

### Step 5: Write Invariant Tests (`pkg/kvcache/kvcache_test.go`)
The golden invariant of any memory manager is **block conservation**:
> At every point in time: `len(freeBlocks) + sum(len(table) for all active seqs) == numBlocks`, and **no physical block ID appears twice** across free list + all active block tables!

Write a helper `assertInvariants(t, bm)` and run a randomized test simulating 200 random allocate / append / free operations verifying `assertInvariants` after every single operation, ending with `UsedBlocks == 0`.

---

## Common Go Pitfalls to Watch Out For

1. **Integer division for ceiling**: Never write `numTokens / blockSize + 1` (that gives `2` instead of `1` when `numTokens == 4, blockSize == 4`!). Use `(numTokens + blockSize - 1) / blockSize` (and handle `numTokens == 0`).
2. **Double-freeing a sequence**: If both finish and abort call `Free(seqID)`, returning the same block IDs to `freeBlocks` twice corrupts the entire pool! Make `Free(seqID)` idempotent: `blocks, ok := bm.blockTables[seqID]; if !ok { return }`.
3. **Partial allocation on error**: Always check `len(freeBlocks) < needed` **before** popping any blocks in `Allocate`, so a failed allocation never leaks blocks.

---

## Verify It Live

```bash
go test -v -race ./...

# Run with a small block pool so you can log block table allocations clearly!
go run ./cmd/server --num-blocks 16 --block-size 4 --max-num-seqs 4

# Send a request with an 8-word prompt + 10 generated tokens (needs ceil(18/4) = 5 blocks)
curl -s http://localhost:8080/v1/completions \
  -d '{"prompt":"one two three four five six seven eight","max_tokens":10,"temperature":0}'
```

---

## Reflection Questions (HITL Checkpoint)

1. With `block_size = 4`, what is the maximum number of wasted token slots per active sequence? Compare that to a contiguous cache pre-allocated for `max_context = 2048`.
2. What tradeoff are you making when choosing a very small `block_size` (like `1`) vs. a very large `block_size` (like `256`)?
3. Why did we make `KeySlot` return a slice view into one giant flat `[]float32` instead of allocating a separate `make([]float32, kvDim)` per token?
