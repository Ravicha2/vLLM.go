package tokenizer

import (
	"strings"
	"unicode"
)

type Tokenizer interface {
	Encode(text string) ([]int, error)
	Decode(ids []int) (string, error)
	VocabSize() int
	BOSTokenID() int // return -1 if no BOS token
	EOSTokenID() int
	Close() error
}

var _ Tokenizer = (*SimpleTokenizer)(nil)

type SimpleTokenizer struct {
	tokenToID 	map[string]int
	idToToken 	[]string
	eosID 		int
	unkID 		int
}

var baseWords = []string{
	"[eos]", "[unk]",
	"the", "a", "an", "is", "are", "in", "on", "of", "to", "for", "and", "with", "by", "from",
	"go", "model", "serving", "engine", "batch", "cache", "token", "tokens", "kv", "paged",
	"fast", "clean", "simple", "loop", "prefill", "decode", "logits", "sampler", "server",
	"request", "response", "stream", "memory", "block", "blocks", "queue", "scheduler",
	"worker", "channel", "goroutine", "context", "timeout", "cancel", "ready", "done",
	"hello", "world", "data", "text", "output", "input", "next", "step", "run", "build",
	"test", "race", "safe", "zero", "latency", "throughput",
}

func NewSimpleTokenizer() *SimpleTokenizer {
	t := &SimpleTokenizer{
		tokenToID: 	make(map[string]int),
		eosID:		0,
		unkID: 		1,
	}
	add := func(tok string) {
		if _, exists := t.tokenToID[tok]; exists {
			return
		}
		id := len(t.idToToken)
		t.tokenToID[tok] = id
		t.idToToken = append(t.idToToken, tok)
	}
	for _, w := range baseWords {
		add(w)
	}

	for r := rune(32); r <= 126; r++ {
		add(string(r))
	}
	add("\n")
	add("\t")
	return t
}

func (t *SimpleTokenizer) VocabSize() int { return len(t.idToToken) }
func (t *SimpleTokenizer) BOSTokenID() int { return -1 }
func (t *SimpleTokenizer) EOSTokenID() int { return t.eosID }
func (t *SimpleTokenizer) Close() error { return nil }

func (t *SimpleTokenizer) Encode(text string) ([]int, error) {
	if text == "" {
		return []int{}, nil
	}
	var ids []int
	runes := []rune(text)
	i := 0
	for i < len(runes) {
		if unicode.IsLetter(runes[i]) || unicode.IsDigit(runes[i]) {
			start := i
			for i < len(runes) && (unicode.IsLetter(runes[i]) || unicode.IsDigit(runes[i])) {
				i++
			}
			word := string(runes[start:i])
			if id, ok := t.tokenToID[word]; ok {
				ids = append(ids, id)
			} else {
				for _, r := range runes[start:i] {
					if cid, ok := t.tokenToID[string(r)]; ok {
						ids = append(ids, cid)
					} else {
						ids = append(ids, t.unkID)
					}
				}
			}
			continue
		}
		ch := string(runes[i])
		if id, ok := t.tokenToID[ch]; ok {
			ids = append(ids, id)
		} else {
			ids = append(ids, t.unkID)
		}
		i++
	}
	return ids, nil
}

func (t *SimpleTokenizer) Decode(ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		if id == t.eosID {
			continue
		}
		if id >= 0 && id < len(t.idToToken) {
			b.WriteString(t.idToToken[id])
		}
	}
	return b.String(), nil
}
