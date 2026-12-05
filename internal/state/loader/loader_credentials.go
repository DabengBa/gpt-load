package loader

import (
	"crypto/subtle"
	"fmt"

	"gpt-load/internal/channel"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/platform/encryption"
	"gpt-load/internal/state"
)

func (l *Loader) validatePersistedCredentials(
	input state.CompileInput,
	entries []state.CredentialEntry,
) error {
	if l.encryption == nil {
		return nil
	}
	type validationTarget struct {
		channelID channel.ID
	}
	targets := make(map[uint]validationTarget, len(input.Groups))
	for _, group := range input.Groups {
		targets[group.ID] = validationTarget{channelID: group.ChannelID}
	}
	for _, entry := range entries {
		target, exists := targets[entry.GroupID]
		if !exists {
			return fmt.Errorf("validate credential %d for group %d: execution target is missing", entry.ID, entry.GroupID)
		}
		plaintext, err := l.encryption.Decrypt(entry.EncryptedValue)
		if err != nil {
			return fmt.Errorf("validate credential %d for group %d: decrypt failed", entry.ID, entry.GroupID)
		}
		raw := []byte(plaintext)
		var canonical []byte
		credential, validateErr := l.channelRegistry.ValidateCredential(target.channelID, raw)
		clear(raw)
		if validateErr != nil {
			return fmt.Errorf("validate credential %d for group %d: stored shape is invalid", entry.ID, entry.GroupID)
		}
		canonical = credential.CanonicalJSON()
		fingerprint := l.encryption.Hash(string(canonical))
		clear(canonical)
		if subtle.ConstantTimeCompare([]byte(fingerprint), []byte(entry.Fingerprint)) != 1 {
			return fmt.Errorf("validate credential %d for group %d: fingerprint mismatch", entry.ID, entry.GroupID)
		}
	}
	return nil
}
func decodePersistedProxy(
	ciphertext string,
	encryptionService encryption.Service,
) (*outboundproxy.Config, error) {
	if encryptionService == nil || ciphertext == "" {
		return nil, fmt.Errorf("proxy encryption service is unavailable")
	}
	plaintext, err := encryptionService.Decrypt(ciphertext)
	if err != nil {
		return nil, fmt.Errorf("decrypt proxy config")
	}
	config, err := outboundproxy.Decode(plaintext)
	if err != nil || config.Mode == outboundproxy.ModeInherit {
		return nil, fmt.Errorf("validate proxy config")
	}
	return &config, nil
}
