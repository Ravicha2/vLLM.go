# Walkthrough #5 (Slice 4): Continuous (Iteration-Level) Batching Scheduler

> **GitHub Issue:** [#5](https://github.com/Ravicha2/vLLM.go/issues/5) · **Type:** `AFK` · **Blocked by:** [#4](https://github.com/Ravicha2/vLLM.go/issues/4)

---

## Learning Goals

| Model Serving Concepts | Go Concepts |
| --- | --- |
| Static batching vs. Continuous (iteration-level) batching | Designing a stateful `Scheduler` struct testable without HTTP |
| FIFO `waiting` queue + active `running` batch (`max_num_seqs`) | Draining pending channel messages before each actor tick |
| Batched model execution (`Execute(batch)` across multiple seqs) | Slice filtering/compaction without bugs |
| Proving concurrent interleaving deterministically | Concurrent tests with `sync.WaitGroup` + `go test -race` |

---

## Mental Model

This is the first major "aha!" moment of vLLM. Instead of running one request from start to finish, the Engine executes **one step at a time across ALL running sequences**:

```
Engine Tick #N:
  1. Drain any newly arrived requests from submitCh -> scheduler.AddRequest(seq)
  2. Drain any cancellations from abortCh           -> scheduler.Abort(seqID)
  3. batch := scheduler.Schedule()
       • Keeps all currently Running seqs
       • Admits Waiting seqs (FIFO) while len(running) < max_num_seqs
  4. logitsBatch := runner.Execute(batch)   <-- ONE batched step for all seqs!
  5. For each seq in batch:
       • Sample next token
       • Append token & stream TokenEvent on seq.outCh
       • If finished (max_tokens / EOS / stop): mark Finished & close outCh
  6. scheduler.RemoveFinished()             <-- Slot opens IMMEDIATELY for Tick #N+1!
```

Watch what happens when Request A (`max_tokens: 3`) and Request B (`max_tokens: 20`) arrive together:
- Ticks 1–3: Batch contains `[A, B]`. Both receive tokens on every tick.
- End of Tick 3: `A` finishes and streams `data: [DONE]` immediately!
- Tick 4: Waiting Request C joins `[B, C]` immediately—zero wasted waiting behind `B`!

---

## Suggested Packages & Files

```
pkg/scheduler/
  scheduler.go       # Scheduler struct, Config, Schedule(), AddRequest(), Abort(), RemoveFinished()
  scheduler_test.go  # Pure deterministic unit tests (no goroutines needed!)
pkg/engine/
  engine.go          # Upgrade Run() to iteration-level actor loop using Scheduler
  engine_test.go     # Concurrent batching test: short req finishes before long req!
```

---

## Step-by-Step Build Plan

### Step 1: Build `pkg/scheduler` (Deep Module, Pure Logic)
Keep `Scheduler` completely free of goroutines, locks, and HTTP—it's pure data structures and policy, owned exclusively by the Engine goroutine!

```go
type Config struct {
    MaxNumSeqs int // e.g., 4
}

type SchedulerOutput struct {
    Scheduled []*sequence.Sequence
}

type Scheduler struct {
    cfg     Config
    waiting []*sequence.Sequence // FIFO queue
    running []*sequence.Sequence // Active batch
}
```

Implement:
- `AddRequest(seq *sequence.Sequence)`: sets `seq.State = sequence.StateWaiting` and appends to `waiting`.
- `Schedule() SchedulerOutput`:
  - While `len(s.running) < s.cfg.MaxNumSeqs && len(s.waiting) > 0`:
    - Pop front of `s.waiting` (`seq := s.waiting[0]; s.waiting = s.waiting[1:]`).
    - Set `seq.State = sequence.StateRunning`.
    - Append to `s.running`.
  - Return a snapshot copy (`slices.Clone(s.running)`) as `SchedulerOutput{Scheduled: ...}`.
- `Abort(seqID string) *sequence.Sequence`: removes `seqID` from either `waiting` or `running`, sets `FinishAbort`, and returns it so Engine can close its `outCh`.
- `RemoveFinished() []*sequence.Sequence`: partitions `s.running` to keep only unfinished sequences and returns the finished ones.
- `HasWork() bool`: `return len(s.running) > 0 || len(s.waiting) > 0`.

### Step 2: Update `ToyModelRunner.Execute(inputs []StepInput)`
Make sure `ToyModelRunner` cleanly handles a **batch** of `N` inputs in one call:
- Simulate one batched step latency (not `N * decodeDelay`! In real GPUs, batching 4 decode tokens takes nearly the same wall-clock time as 1 decode token because decode is memory-bandwidth-bound!).
- Return `logits` slice of length `len(inputs)` where `logits[i]` corresponds to `inputs[i]`.

### Step 3: Upgrade `pkg/engine` to the Continuous-Batching Actor Loop
Add a non-blocking `drainControlChannels()` helper called at the top of every iteration:
```go
func (e *Engine) drainControlChannels() {
    for {
        select {
        case req := <-e.submitCh:
            e.active[req.seq.ID] = req
            e.scheduler.AddRequest(req.seq)
        case id := <-e.abortCh:
            if seq := e.scheduler.Abort(id); seq != nil {
                e.closeRequest(id)
            }
        default:
            return
        }
    }
}
```
And when `!e.scheduler.HasWork()`, block on `select` waiting for `<-ctx.Done()`, `<-e.submitCh`, or `<-e.abortCh` so idle CPU usage is 0%!

### Step 4: Wire `--max-num-seqs` Flag in `cmd/server/main.go`
Default to `4` (and try setting `--max-num-seqs 2` during manual testing so you can easily see queuing!).

### Step 5: Write Proving Tests
1. **Unit tests in `pkg/scheduler/scheduler_test.go`**:
   - FIFO order preserved when `5` requests arrive with `MaxNumSeqs = 2`.
   - Finishing 1 running sequence immediately admits the next waiting sequence on the very next `Schedule()` call.
   - Aborting a waiting sequence removes it without disturbing running sequences.
2. **End-to-end interleaving test in `pkg/engine/engine_test.go`**:
   - Set `decodeDelay = 20ms`, `MaxNumSeqs = 4`.
   - Submit `longReq` (`max_tokens: 20`) and immediately submit `shortReq` (`max_tokens: 3`).
   - Assert `shortReq` completes **strictly before** `longReq`! (With static/serial serving, `shortReq` would finish after `longReq`.)

---

## Common Go Pitfalls to Watch Out For

1. **Busy-spinning CPU at 100%**: If your `for` loop has a `default:` branch even when `HasWork() == false`, it spins millions of times per second! Always block on channels when idle.
2. **Popping from a Go slice without nil-ing the element**: `s.waiting[0] = nil; s.waiting = s.waiting[1:]` allows Go's garbage collector to reclaim the popped `*Sequence` pointer immediately.
3. **Closing channels twice on simultaneous finish + abort**: Check `req, ok := e.active[id]; if !ok { return }` before `delete(e.active, id); close(req.outCh)`.

---

## Verify It Live

```bash
go test -v -race ./...

# Start server with slow decode delay and max 2 concurrent sequences
go run ./cmd/server --max-num-seqs 2 --prefill-delay 50ms --decode-delay 200ms

# Fire a LONG request in the background and a SHORT request right after:
curl -sN http://localhost:8080/v1/completions \
  -d '{"prompt":"long job","max_tokens":20,"stream":true,"temperature":0}' > /tmp/long.out &
sleep 0.1
time curl -sN http://localhost:8080/v1/completions \
  -d '{"prompt":"short job","max_tokens":3,"stream":true,"temperature":0}'
```
Notice how the short request finishes in ~0.7s while the long request is still streaming for ~4 seconds!

---

## Reflection Questions

1. Why does batching 4 decode requests on a real GPU take almost the same latency as 1 decode request, whereas prefill scales roughly linearly with total tokens?
2. What happens if 100 concurrent requests arrive at once when `max_num_seqs = 4`? Which requests wait and in what order do they run?
3. Currently `Scheduler` only limits `max_num_seqs` (count of sequences). Why is sequence count alone NOT enough to prevent Out-Of-Memory (OOM) in real LLM serving? (Answer: a 2,000-token sequence uses 100× more KV cache than a 20-token sequence → Slice 5!)
