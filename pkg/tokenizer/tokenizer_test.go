package tokenizer

import (
	"slices"
	"testing"
)

func TestSimpleTokenizer_RoundTrip(t *testing.T) {
	tok := NewSimpleTokenizer()
	defer tok.Close()

	cases := []string{
		"go model serving",
		"hello world!",
		"unknownword123 + punctuation.",
		"",
	}

	for _, tc := range cases {
		ids, err := tok.Encode(tc)
		if err != nil {
			t.Fatalf("Encode(%q) error: %v", tc, err)
		}
		got, err := tok.Decode(ids)
		if err != nil {
			t.Fatalf("Decode(%v) error: %v", ids, err)
		}
		if got != tc {
			t.Errorf("round-trip(%q): got %q (id=%v)", tc, got, ids)
		}
		for _, id := range ids {
			if id < 0 || id >= tok.VocabSize() {
				t.Errorf("id %d out of range [0, %d)", id, tok.VocabSize())
			}
		}
	}
}

func TestSimpleTokenizer_Deterministic(t *testing.T) {
	tok := NewSimpleTokenizer()
	defer tok.Close()

	a, err := tok.Encode("go batch cache")
	if err != nil {
		t.Fatalf("Encode #1 error: %v", err)
	}
	b, err := tok.Encode("go batch cache")
	if err != nil {
		t.Fatalf("Encode #2 error: %v", err)
	}
	if !slices.Equal(a, b) {
		t.Fatalf("expected deterministic encode: %v vs %v", a, b)
	}
}