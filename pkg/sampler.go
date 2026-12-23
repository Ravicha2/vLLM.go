package sampler

import (
	"cmp"
	"errors"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/Ravicha2/vLLM.go/pkg/sequence"
)

type tokenProb struct {
	id int
	prob float64
}

func Sample(logits []float32, params sequence.SamplingParams, rng *rand.Rand) (int, error) {
	if len(logits) == 0 {
		return 0, errors.New("sampler: empty logits")
	}	
}