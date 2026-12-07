package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func testHealth(t *test.T) {
	srv := New()

	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	req := httptest.NewRecorder()
}