package control

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"gpt-load/internal/platform/config"
)

func TestAccessKeyConcurrencyHTTP(t *testing.T) {
	initControlI18n(t)
	f := newServiceFixture(t)
	f.service.random = bytes.NewReader(make([]byte, 32))
	e := gin.New()
	NewServer(&config.Config{AuthKey: "auth"}, f.service).RegisterRoutes(e)
	call := func(method, path, body string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("Authorization", "Bearer auth")
		r.Header.Set("Content-Type", "application/json")
		if method == http.MethodPost {
			setRequiredTestIdempotencyHeader(r)
		}
		w := httptest.NewRecorder()
		e.ServeHTTP(w, r)
		return w
	}
	w := call(http.MethodPost, "/api/access-keys", `{"name":"concurrent","concurrency_limit":8}`)
	if w.Code != 200 {
		t.Fatalf("create: %d %s", w.Code, w.Body.String())
	}
	var payload struct {
		Data struct {
			ID    uint `json:"id"`
			Limit int  `json:"concurrency_limit"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Data.Limit != 8 {
		t.Fatalf("create limit = %d, want 8", payload.Data.Limit)
	}
	row := loadAccessKeyRow(t, f.db, payload.Data.ID)
	if row.ConcurrencyLimit != 8 || f.manager.Current().AccessKeysByHash[row.KeyHash].ConcurrencyLimit != 8 {
		t.Fatal("concurrency limit was not persisted and loaded into snapshot")
	}
	path := "/api/access-keys/" + strconv.FormatUint(uint64(payload.Data.ID), 10)
	for _, body := range []string{`{"concurrency_limit":-1}`, `{"concurrency_limit":null}`} {
		if result := call(http.MethodPut, path, body); result.Code != 400 {
			t.Fatalf("invalid update: %d %s", result.Code, result.Body.String())
		}
	}
	if result := call(http.MethodPut, path, `{"name":"renamed"}`); result.Code != 200 {
		t.Fatal(result.Body.String())
	}
	if got := loadAccessKeyRow(t, f.db, payload.Data.ID).ConcurrencyLimit; got != 8 {
		t.Fatalf("omitted limit = %d", got)
	}
	if result := call(http.MethodPut, path, `{"concurrency_limit":0}`); result.Code != 200 {
		t.Fatal(result.Body.String())
	}
	if got := loadAccessKeyRow(t, f.db, payload.Data.ID).ConcurrencyLimit; got != 0 {
		t.Fatalf("cleared limit = %d", got)
	}
}
