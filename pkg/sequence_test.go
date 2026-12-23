package sequence

import "testing"

func TestSequenceLifeCycle(t *testing.T) {
	prompt := []int{2,3,4}
	seq := New("seq-1", prompt, SamplingParams{MaxTokens: 5})

	prompt[0] = 999
	if seq.PromptTokens[0] != 2 {
		t.Fatalf("expected defensive copy, got %d", seq.PromptTokens[0])
	}

	if seq.State != StateWaiting || seq.IsFinished() {
		t.Fatalf("expected StateWaiting and not finished")
	}
	if seq.TotalTokens() != 3 {
		t.Fatalf("expect 3 total tokens, got %d", seq.TotalTokens())
	}

	seq.State = StateRunning
	seq.AppendToken(10)
	seq.AppendToken(11)

	if len(seq.OutputTokens) != 2 || seq.TotalTokens() != 5 {
		t.Fatalf("unexpected token counts: out=%d total=%d", len(seq.OutputTokens), seq.TotalTokens())
	}

	seq.Finish(FinishLength)
	if !seq.IsFinished() || seq.FinishReason != FinishLength {
		t.Fatalf("expected finished with reason length, got state=%v reason=%q", seq.State, seq.FinishReason)
	}
}