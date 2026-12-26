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

	if params.Temperature <= 0 {
		bestID := 0
		bestVal := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = i
			}
		}
		return bestID, nil
	}

	if rng == nil {
		return 0, errors.New("sampler: rng must not be nil when temperature > 0")
	}

	scaled := make([]float64, len(logits))
	maxScaled := math.Inf(-1)
	for i, v := range logits {
		s := float64(v) / params.Temperature
		scaled[i] = s
		if s > maxScaled {
			maxScaled = s
		}
	}

	candidates := make([]tokenProb, len(logits))
	var sumExp float64
	for i, s := range scaled {
		e := math.Exp(s - maxScaled)
		candidates[i] = tokenProb{id: i, prob: e}
		sumExp += e
	}
	for i := range candidates {
		candidates[i].prob /= sumExp
	}

	slices.SortFunc(candidates, func(a, b tokenProb) int {
		if c := cmp.Compare(b.prob, a.prob); c != 0 {
			return c
		}
		return cmp.Compare(a.id, b.id)
	})

	if params.TopK > 0 && params.TopK < len(candidates) {
		candidates = candidates[:params.TopK]
	}

	if params.TopP > 0 && params.TopP < 1.0 {
		var cumProb float64
		cutoff := len(candidates)
		for i, c := range candidates {
			cumProb += c.prob
			if cumProb >= params.TopP {
				cutoff = i + 1
				break
			}
		}
		candidates = candidates[:cutoff]
	}

	var totalProb float64
	for _, c := range candidates {
		totalProb += c.prob
	}
	u := rng.Float64() * totalProb
	var acc float64
	for _, c := range candidates {
		acc += c.prob
		if u < acc {
			return c.id, nil
		}
	}
	return candidates[len(candidates)-1].id, nil
}