package sequence

type State int

const (
	StateWaiting State = iota
	StateRunning
	StatePreempted
	StateFinished
)

type FinishReason string

const (
	FinishNone 		FinishReason = ""
	FinishLength 	FinishReason = "length"
	FinishStop 		FinishReason = "stop"
	FinishAbort 	FinishReason = "abort"
)

type SamplingParams struct {
	MaxTokens 		int
	Temperature		float64
	TopK			int
	TopP			float64
	Seed			uint64
	Stop			[]string
}

type Sequence struct {
	ID				string
	PromptTokens	[]int
	OutputTokens	[]int
	State			State
	FinishReason	FinishReason
	Params			SamplingParams
}

func New(id string, promptTokens []int, params SamplingParams) *Sequence {
	promptCopy := append([]int(nil), promptTokens...)
	params.Stop := append([]string(nil), params.Stop...)

	return &Sequence{
		ID:					id,
		PromptTokens: 		promptCopy,
		OutputTokens: 		make([]int, 0, max(params.MaxTokens, 0)),
		State:				StateWaiting,
		FinishReason:		FinishNone,
		Params:				params,
	}
}

func (s *Sequence) TotalTokens() int {
	return len(s.PromptTokens) + len(s.OutputTokens)
}

func (s *Sequence) AppendToken(id int) {
	s.OutputTokens = append(s.OutputTokens, id)
}

func (s *Sequence) IsFinished() bool {
	return s.State == StateFinished
}

func (s *Sequence) Finish(reason FinishReason) {
	s.State = StateFinished
	s.FinishReason = reason
}