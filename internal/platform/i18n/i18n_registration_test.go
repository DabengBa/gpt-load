package i18n

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/nicksnyder/go-i18n/v2/i18n"
	"golang.org/x/text/language"
)

func TestLoadMessageFilePropagatesRegistrationFailure(t *testing.T) {
	previous := bundle
	t.Cleanup(func() { bundle = previous })

	bundle = i18n.NewBundle(language.MustParse("zxx"))
	bundle.RegisterUnmarshalFunc("json", json.Unmarshal)
	err := loadMessageFile("zxx")
	if err == nil || !strings.Contains(err.Error(), "no plural rule registered") {
		t.Fatalf("loadMessageFile(zxx) error = %v, want registration failure", err)
	}
}
