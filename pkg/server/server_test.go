package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func testHealth(t *testing.T) {
	srv := New()

	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	rec := httptest.NewRecorder()

	srv.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("got status %d, want %d", rec.Code, http.StatusOK)
	}

	var body map[string]string
	if err := json.NewDecoder(rec.Body).Decode(&body); err != nil {
		t.Fatalf("failed to decode JSON: %v", err)
	}
	if body["status"] != "ok" {
		t.Errorf("got status %q, want %q", body["status"], "ok")
	}
}

func TestCompletions(t *testing.T) {
	srv := New()

	tests := []struct {
		name       string
		method     string
		body       string
		wantStatus int
		checkBody  func(t *testing.T, rec *httptest.ResponseRecorder)
	}{
		{
			name:       "valid request",
			method:     http.MethodPost,
			body:       `{"model":"toy","prompt":"hello world","max_tokens":8}`,
			wantStatus: http.StatusOK,
			checkBody: func(t *testing.T, rec *httptest.ResponseRecorder) {
				var resp CompletionResponse
				if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
					t.Fatalf("failed to decode response: %v", err)
				}
				if resp.Object != "text_completion" {
					t.Errorf("got object %q, want %q", resp.Object, "text_completion")
				}
				if !strings.HasPrefix(resp.ID, "cmpl-") {
					t.Errorf("got id %q, want prefix %q", resp.ID, "cmpl-")
				}
				if resp.Model != "toy" {
					t.Errorf("got model %q, want %q", resp.Model, "toy")
				}
				if len(resp.Choices) != 1 {
					t.Fatalf("got %d choices, want 1", len(resp.Choices))
				}
				if resp.Choices[0].Text != "echo: hello world" {
					t.Errorf("got text %q, want %q", resp.Choices[0].Text, "echo: hello world")
				}
				if resp.Choices[0].FinishReason != "stop" {
					t.Errorf("got finish_reason %q, want %q", resp.Choices[0].FinishReason, "stop")
				}
			},
		},
		{
			name:       "defaults applied when model omitted",
			method:     http.MethodPost,
			body:       `{"prompt":"hi"}`,
			wantStatus: http.StatusOK,
			checkBody: func(t *testing.T, rec *httptest.ResponseRecorder) {
				var resp CompletionResponse
				if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
					t.Fatalf("failed to decode response: %v", err)
				}
				if resp.Model != "vllm-go-toy" {
					t.Errorf("got model %q, want %q", resp.Model, "vllm-go-toy")
				}
			},
		},
		{
			name:       "malformed JSON",
			method:     http.MethodPost,
			body:       `{bad json`,
			wantStatus: http.StatusBadRequest,
			checkBody: func(t *testing.T, rec *httptest.ResponseRecorder) {
				var errResp ErrorResponse
				if err := json.NewDecoder(rec.Body).Decode(&errResp); err != nil {
					t.Fatalf("failed to decode error response: %v", err)
				}
				if errResp.Error.Message == "" {
					t.Errorf("expected non-empty error message")
				}
			},
		},
		{
			name:       "empty prompt",
			method:     http.MethodPost,
			body:       `{"prompt":""}`,
			wantStatus: http.StatusBadRequest,
			checkBody: func(t *testing.T, rec *httptest.ResponseRecorder) {
				var errResp ErrorResponse
				if err := json.NewDecoder(rec.Body).Decode(&errResp); err != nil {
					t.Fatalf("failed to decode error response: %v", err)
				}
				if errResp.Error.Type != "invalid_request_error" {
					t.Errorf("got error type %q, want %q", errResp.Error.Type, "invalid_request_error")
				}
			},
		},
		{
			name:       "whitespace only prompt",
			method:     http.MethodPost,
			body:       `{"prompt":"   \t\n  "}`,
			wantStatus: http.StatusBadRequest,
		},
		{
			name:       "wrong HTTP method",
			method:     http.MethodGet,
			body:       ``,
			wantStatus: http.StatusMethodNotAllowed,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(tc.method, "/v1/completions", strings.NewReader(tc.body))
			rec := httptest.NewRecorder()

			srv.ServeHTTP(rec, req)

			if rec.Code != tc.wantStatus {
				t.Fatalf("got status %d, want %d (body: %s)", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if tc.checkBody != nil {
				tc.checkBody(t, rec)
			}
		})
	}
}
