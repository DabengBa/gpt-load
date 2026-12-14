package gateway

import (
	"encoding/json"
	"github.com/maximhq/bifrost/core/providers/openai"
	"strings"
	"testing"
	"time"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func TestReserveOutputTokensIsReadWhenHandlerIsConstructed(t *testing.T) {
	t.Setenv(accessQuotaReserveOutputTokensEnv, "8192")
	withEnv := NewHandler(nil, nil, nil, nil, nil, dialect.Set{}, nil, nil, nil, nil, nil)
	if withEnv.reserveOutputTokens != 8192 {
		t.Fatalf("reserveOutputTokens = %d, want 8192", withEnv.reserveOutputTokens)
	}

	t.Setenv(accessQuotaReserveOutputTokensEnv, "")
	defaultHandler := NewHandler(nil, nil, nil, nil, nil, dialect.Set{}, nil, nil, nil, nil, nil)
	if defaultHandler.reserveOutputTokens != defaultReserveOutputTokens {
		t.Fatalf("reserveOutputTokens = %d, want %d", defaultHandler.reserveOutputTokens, defaultReserveOutputTokens)
	}
}

func TestEstimateAttemptReservationCapsOutputAndUsesFrozenPrice(t *testing.T) {
	table := mustGatewayPriceTable(t, 1_000_000_000, true)
	frozen := frozenAttemptPricing{
		channelID:     string(channel.OpenAI),
		upstreamModel: "gpt-4o",
		table:         table,
		applicable:    true,
		metadataSet:   true,
	}
	body := []byte(`{"model":"gpt-4o","max_tokens":131072,"messages":[{"role":"user","content":"` + strings.Repeat("x", 4000) + `"}]}`)
	got := estimateAttemptReservation(frozen, body, defaultReserveOutputTokens)
	want := int64((1000 + defaultReserveOutputTokens) * 1_000)
	if got != want {
		t.Fatalf("estimateAttemptReservation() = %d, want %d", got, want)
	}

	frozen.applicable = false
	if got := estimateAttemptReservation(frozen, body, defaultReserveOutputTokens); got != 0 {
		t.Fatalf("unpriced estimate = %d, want 0", got)
	}
}

func TestGatewayReservationAdmitsAndAdjustsOnce(t *testing.T) {
	runtime := accessquota.NewRuntime()
	if err := runtime.Reconcile(map[uint][]accessquota.Rule{1: {
		{ID: 1, Revision: 1, Kind: accessquota.KindTotal, LimitNanoUSD: 1_000_000},
	}}); err != nil {
		t.Fatal(err)
	}
	handler := &Handler{reserveOutputTokens: 10, accessQuota: runtime, now: func() time.Time { return time.Unix(7_000, 0) }}
	admission := &requestAccessQuotaAdmission{accessKeyID: 1, concurrencyLimit: 1}
	frozen := frozenAttemptPricing{
		channelID:     string(channel.OpenAI),
		upstreamModel: "gpt-4o",
		table:         mustGatewayPriceTable(t, 1_000_000, true),
		applicable:    true,
		metadataSet:   true,
	}
	recorder := newRequestRecorder(nil, "req", time.Unix(7_000, 0), 1, "openai", handler.now)
	if d, _ := handler.reserveAttemptBudget(admission, frozen, nil, recorder); !d.Allowed {
		t.Fatal("first reservation was rejected")
	}
	if got := runtime.Stats(); got.InFlight != 1 || got.ReservedNanoUSD != admission.reservedNanoUSD {
		t.Fatalf("stats after admission = %#v, reserved=%d", got, admission.reservedNanoUSD)
	}
	handler.reserveOutputTokens = 20
	if d, _ := handler.reserveAttemptBudget(admission, frozen, nil, recorder); !d.Allowed {
		t.Fatal("adjustment was rejected")
	}
	if got := runtime.Stats(); got.ReservedNanoUSD != 20 {
		t.Fatalf("stats after adjustment = %#v", got)
	}
	completion := runtime.Complete(admission.ticket, 0)
	if !completion.Completed || runtime.Stats().InFlight != 0 || runtime.Stats().ReservedNanoUSD != 0 {
		t.Fatalf("completion = %#v stats = %#v", completion, runtime.Stats())
	}
}

func TestReservationUsesConvertedEffectiveRequest(t *testing.T) {
	frozen := frozenAttemptPricing{
		channelID:     string(channel.OpenAI),
		upstreamModel: "gpt-4o",
		applicable:    true,
		metadataSet:   true,
		table:         mustGatewayPriceTable(t, 1_000_000_000, true),
	}
	original := []byte(`{"model":"alias","input":"` + strings.Repeat("x", 4000) + `","max_tokens":131072}`)
	effective := []byte(`{"model":"gpt-4o","input":"hi","max_tokens":32}`)
	if got, want := estimateAttemptReservation(frozen, effective, defaultReserveOutputTokens), int64(32*1_000); got != want {
		t.Fatalf("converted reservation=%d want=%d", got, want)
	}
	if _, originalTokens := reservationTokens(original, frozen.channelID, frozen.upstreamModel, defaultReserveOutputTokens); originalTokens != defaultReserveOutputTokens {
		t.Fatalf("original output tokens=%d, want server cap", originalTokens)
	}
}

func TestHandlerFrozenPricingUsesPreparedObservationsAndSelection(t *testing.T) {
	handler := &Handler{priceTables: &mutableGatewayPriceTableProvider{table: mustGatewayPriceTable(t, 1, true)}}
	model := "gpt-4o"
	frozen := handler.freezeAttemptPricing(
		scheduler.Selection{ChannelID: channel.OpenAI, GroupID: 3, UpstreamModelID: &model},
		dialect.RequestMetadata{Model: &model, ObserveUsage: true},
		true,
	)
	if frozen.channelID != string(channel.OpenAI) || frozen.groupID != 3 || frozen.upstreamModel != model || !frozen.applicable || frozen.table == nil {
		t.Fatalf("frozen pricing = %#v", frozen)
	}
	var _ *state.ConfigSnapshot
}

func TestReservationConversionLimits(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","max_completion_tokens":27,"max_tokens":1}`)
	var req openai.OpenAIChatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	want := req.ToBifrostChatRequest(nil).Params.MaxCompletionTokens
	if _, n := reservationTokens(body, "openai", "gpt-4o", 4096); n != int64(*want) {
		t.Errorf("chat %d want %d", n, *want)
	}
	if _, n := reservationTokens([]byte(`{"generation_config":{"max_output_tokens":42}}`), "gemini", "gemini-2.5-flash", 4096); n != 42 {
		t.Errorf("gemini %d", n)
	}
}
