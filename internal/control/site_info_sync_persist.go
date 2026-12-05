package control

import (
	"encoding/json"
	"math"
	"strings"

	"gorm.io/gorm"

	"gpt-load/internal/storage/models"
)

type siteSyncFields map[string]any

func siteSyncUpdates(
	cfg models.GroupSiteConfig,
	user struct {
		Quota *int64 `json:"quota"`
		Group string `json:"group"`
	},
	siteName, tokenGroup, effectiveGroup string,
	ratio *float64,
	storedAmount, storedQuotaPerUnit any,
	symbol, token string,
	statusErr, noticeErr, enrichmentErr error,
	conversionOK, announcementsOK, noticeOK bool,
	now int64,
) siteSyncFields {
	updates := siteSyncFields{
		"status": "ok", "last_error": "", "fetched_at_ms": now,
		"last_attempt_at_ms": now, "updated_at_ms": now, "site_name": siteName,
		"balance_quota": user.Quota, "quota_per_unit": storedQuotaPerUnit,
		"remaining_amount": storedAmount, "currency_symbol": symbol,
		"user_group": user.Group, "token_group": tokenGroup,
		"effective_group": effectiveGroup, "group_ratio": ratio,
		"announcement_status": "error", "notice_status": "error",
		"announcement_last_error": sanitizeSiteError(statusErr, token),
		"notice_last_error":       sanitizeSiteError(noticeErr, token),
	}
	if enrichmentErr != nil {
		delete(updates, "token_group")
		delete(updates, "effective_group")
		delete(updates, "group_ratio")
		updates["status"] = "error"
		updates["last_error"] = sanitizeSiteError(enrichmentErr, token)
	}
	if !conversionOK {
		delete(updates, "quota_per_unit")
		delete(updates, "remaining_amount")
		delete(updates, "currency_symbol")
		updates["status"] = "error"
		updates["last_error"] = "site status unavailable or invalid"
	}
	if announcementsOK {
		updates["announcement_status"] = "ok"
		updates["announcement_fetched_at_ms"] = now
	}
	if noticeOK {
		updates["notice_status"] = "ok"
		updates["notice_fetched_at_ms"] = now
	}
	return updates
}

func persistSiteSyncSnapshot(
	tx *gorm.DB,
	id uint,
	cfg models.GroupSiteConfig,
	updates siteSyncFields,
	siteName, token string,
	announcementsOK, noticeOK bool,
	announcements []json.RawMessage,
	notice string,
	now int64,
) error {
	result := tx.Model(&models.GroupSiteConfig{}).
		Where("group_id = ? AND config_version = ?", id, cfg.ConfigVersion).
		Updates(map[string]any(updates))
	if result.Error != nil {
		return result.Error
	}
	if result.RowsAffected == 0 {
		return nil
	}
	var old []models.SiteAnnouncement
	if err := tx.Where("group_id = ?", id).Find(&old).Error; err != nil {
		return err
	}
	previousByKey := make(map[string]int64, len(old))
	for _, a := range old {
		previousByKey[a.DedupKey] = a.EventAtMS
	}
	insert := func(source string, records []models.SiteAnnouncement) error {
		if err := tx.Where("group_id = ? AND source = ?", id, source).
			Delete(&models.SiteAnnouncement{}).Error; err != nil {
			return err
		}
		for i := range records {
			if err := tx.Create(&records[i]).Error; err != nil {
				return err
			}
		}
		return nil
	}
	if announcementsOK {
		records, seen := []models.SiteAnnouncement{}, map[string]bool{}
		for _, raw := range announcements {
			record, key, ok := parseSiteSyncAnnouncement(raw, cfg, siteName, previousByKey, now)
			if !ok || seen[key] {
				continue
			}
			seen[key] = true
			records = append(records, record)
		}
		if err := insert("announcement", records); err != nil {
			return err
		}
	}
	if noticeOK {
		records := []models.SiteAnnouncement{}
		notice = strings.TrimSpace(notice)
		if notice != "" {
			key := siteDedup("notice", notice)
			event := previousByKey[key]
			if event == 0 {
				event = now
			}
			records = append(records, models.SiteAnnouncement{
				GroupID: id, SiteRootURL: cfg.SiteRootURL, SiteName: siteName,
				DedupKey: key, Content: notice, Level: "default", Source: "notice",
				EventAtMS: event, FetchedAtMS: now,
			})
		}
		if err := insert("notice", records); err != nil {
			return err
		}
	}
	return nil
}

func parseSiteSyncAnnouncement(
	raw json.RawMessage,
	cfg models.GroupSiteConfig,
	siteName string,
	previous map[string]int64,
	now int64,
) (models.SiteAnnouncement, string, bool) {
	var a siteAnnouncement
	if json.Unmarshal(raw, &a) != nil {
		return models.SiteAnnouncement{}, "", false
	}
	var extra string
	_ = json.Unmarshal(a.Extra, &extra)
	var publishDate, announcementType string
	_ = json.Unmarshal(a.PublishDate, &publishDate)
	_ = json.Unmarshal(a.Type, &announcementType)
	key := siteDedup("announcement", a.Content, extra, publishDate, announcementType)
	fallback := previous[key]
	if fallback == 0 {
		fallback = now
	}
	level := announcementType
	if level == "" {
		level = "default"
	}
	return models.SiteAnnouncement{
		GroupID: cfg.GroupID, SiteRootURL: cfg.SiteRootURL, SiteName: siteName,
		DedupKey: key, Content: a.Content, Extra: extra, Level: level,
		Source: "announcement", EventAtMS: siteEventAt(publishDate, fallback),
		FetchedAtMS: now,
	}, key, true
}

func siteSyncAmount(
	user struct {
		Quota *int64 `json:"quota"`
		Group string `json:"group"`
	},
	quotaPerUnit float64,
	currencyType, customSymbol string,
	customRate, usdRate float64,
) (string, any, any, bool) {
	if quotaPerUnit <= 0 {
		quotaPerUnit = 500000
	}
	var amount float64
	symbol, amount := siteInfoAmount(*user.Quota, quotaPerUnit, currencyType, customSymbol, customRate, usdRate)
	if math.IsInf(amount, 0) || math.IsNaN(amount) {
		return "", nil, nil, false
	}
	return symbol, amount, quotaPerUnit, true
}

func ensureSiteSyncUserGroup(user *struct {
	Quota *int64 `json:"quota"`
	Group string `json:"group"`
}) {
	user.Group = strings.TrimSpace(user.Group)
	if user.Group == "" {
		user.Group = "default"
	}
}
