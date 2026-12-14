package requestlog

import (
	"testing"

	"gpt-load/internal/pricing"
)

func TestFinalPricingReceiptDoesNotUseEarlierAttempt(t *testing.T) {
	record := Record{GroupID: 1, CredentialID: 2}
	attempts := []Attempt{
		{GroupID: 1, CredentialID: 2, PricingReceipt: &pricing.Receipt{}},
		{GroupID: 1, CredentialID: 2},
	}
	if got := finalPricingReceipt(record, attempts); got != nil {
		t.Fatalf("final attempt has no receipt, got earlier receipt: %+v", got)
	}
}
