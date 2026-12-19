package pricing

import (
	"fmt"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// NewTableWithPatterns validates and deep-clones exact rules and wildcard
// pattern rules into an immutable pricing snapshot.
func NewTableWithPatterns(rules []Rule, patterns []PatternRule) (*Table, error) {
	table := &Table{
		rules:    make(map[Identity]Rule, len(rules)),
		patterns: make([]PatternRule, 0, len(patterns)),
	}
	for _, rule := range rules {
		if err := validateRule(rule); err != nil {
			return nil, err
		}
		if _, exists := table.rules[rule.Identity]; exists {
			return nil, fmt.Errorf(
				"duplicate pricing identity channel_id=%q model_id=%q",
				rule.Identity.ChannelID,
				rule.Identity.ModelID,
			)
		}
		table.rules[rule.Identity] = cloneRule(rule)
	}
	seenPatterns := make(map[string]struct{}, len(patterns))
	for _, pattern := range patterns {
		if err := validatePatternRule(pattern); err != nil {
			return nil, err
		}
		key := pattern.ChannelID + "\x00" + strings.ToLower(pattern.Pattern)
		if _, exists := seenPatterns[key]; exists {
			return nil, fmt.Errorf(
				"duplicate pricing pattern channel_id=%q pattern=%q",
				pattern.ChannelID,
				pattern.Pattern,
			)
		}
		seenPatterns[key] = struct{}{}
		table.patterns = append(table.patterns, clonePatternRule(pattern))
	}
	sort.SliceStable(table.patterns, func(i, j int) bool {
		return patternRulePrecedes(table.patterns[i], table.patterns[j])
	})
	return table, nil
}

// LookupWithMatch resolves exact rules first. An automatic empty placeholder
// row (not manual and no price set) falls through to pattern rules, whereas an
// explicit manual row (including user-marked unpriced) always wins.
func (table *Table) LookupWithMatch(identity Identity) (Rule, string, bool) {
	if table == nil {
		return Rule{}, "", false
	}
	if rule, ok := table.rules[identity]; ok {
		if rule.IsManual || ruleHasAnyPrice(rule) {
			return cloneRule(rule), "", true
		}
		if matched, found := table.MatchPatternRule(identity); found {
			return ruleFromPattern(identity, matched), matched.Pattern, true
		}
		return cloneRule(rule), "", true
	}
	matched, ok := table.MatchPatternRule(identity)
	if !ok {
		return Rule{}, "", false
	}
	return ruleFromPattern(identity, matched), matched.Pattern, true
}

func ruleFromPattern(identity Identity, matched PatternRule) Rule {
	return cloneRule(Rule{
		Identity:      identity,
		Prices:        matched.Prices,
		ContextTiers:  matched.ContextTiers,
		ModeSchedules: matched.ModeSchedules,
		IsManual:      true,
	})
}

// MatchPatternRule returns the highest-precedence pattern rule matching
// identity, regardless of whether an exact rule exists.
func (table *Table) MatchPatternRule(identity Identity) (PatternRule, bool) {
	if table == nil || identity.ModelID == "" {
		return PatternRule{}, false
	}
	var best PatternRule
	found := false
	for _, candidate := range table.patterns {
		if candidate.ChannelID != "" && candidate.ChannelID != identity.ChannelID {
			continue
		}
		if !MatchPattern(candidate.Pattern, identity.ModelID) {
			continue
		}
		if !found || patternRuleMatchesBefore(candidate, best) {
			best = candidate
			found = true
		}
	}
	if !found {
		return PatternRule{}, false
	}
	return clonePatternRule(best), true
}

// ValidatePattern checks a wildcard model pricing pattern.
func ValidatePattern(pattern string) error {
	if len(pattern) == 0 || len(pattern) > maxModelIDBytes {
		return fmt.Errorf("pattern must be 1 through %d bytes", maxModelIDBytes)
	}
	if strings.TrimSpace(pattern) != pattern {
		return fmt.Errorf("pattern must not have surrounding whitespace")
	}
	for _, r := range pattern {
		if unicode.IsControl(r) {
			return fmt.Errorf("pattern must not contain control characters")
		}
	}
	return nil
}

// MatchPattern performs iterative case-insensitive glob matching where `*`
// matches zero or more runes and `?` matches exactly one rune.
func MatchPattern(pattern, value string) bool {
	p := []rune(strings.ToLower(pattern))
	v := []rune(strings.ToLower(value))
	pi, vi := 0, 0
	starIdx := -1
	matchIdx := 0

	for vi < len(v) {
		if pi < len(p) && (p[pi] == '?' || p[pi] == v[vi]) {
			pi++
			vi++
			continue
		}
		if pi < len(p) && p[pi] == '*' {
			starIdx = pi
			matchIdx = vi
			pi++
			continue
		}
		if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			vi = matchIdx
			continue
		}
		return false
	}
	for pi < len(p) && p[pi] == '*' {
		pi++
	}
	return pi == len(p)
}

// PatternSpecificity counts non-wildcard runes in pattern.
func PatternSpecificity(pattern string) int {
	count := 0
	for _, r := range pattern {
		if r != '*' && r != '?' {
			count++
		}
	}
	return count
}

func validatePatternRule(rule PatternRule) error {
	if rule.ChannelID != "" {
		if err := validateChannelID(rule.ChannelID); err != nil {
			return err
		}
	}
	if err := ValidatePattern(rule.Pattern); err != nil {
		return err
	}
	if err := validatePrices(rule.Prices); err != nil {
		return err
	}
	if !hasSetPrice(rule.Prices) && len(rule.ContextTiers) == 0 && len(rule.ModeSchedules) == 0 {
		return fmt.Errorf("pattern rule must set at least one price")
	}
	if err := validateContextTiers(rule.ContextTiers); err != nil {
		return err
	}
	for mode, schedule := range rule.ModeSchedules {
		if !mode.Valid() || mode == ModeStandard {
			return fmt.Errorf("invalid non-standard pricing mode %q", mode)
		}
		if err := validatePrices(schedule.Prices); err != nil {
			return err
		}
		if !hasSetPrice(schedule.Prices) {
			return fmt.Errorf("pricing mode %q must set at least one price", mode)
		}
		if mode == ModeFast && len(schedule.ContextTiers) > 0 {
			return fmt.Errorf("pricing mode %q does not support context tiers", mode)
		}
		if err := validateContextTiers(schedule.ContextTiers); err != nil {
			return fmt.Errorf("pricing mode %q: %w", mode, err)
		}
	}
	return nil
}

func ruleHasAnyPrice(rule Rule) bool {
	return hasSetPrice(rule.Prices) || len(rule.ContextTiers) > 0 || len(rule.ModeSchedules) > 0
}

func patternRulePrecedes(left, right PatternRule) bool {
	leftScoped := left.ChannelID != ""
	rightScoped := right.ChannelID != ""
	if leftScoped != rightScoped {
		return leftScoped
	}
	if left.Priority != right.Priority {
		return left.Priority > right.Priority
	}
	leftSpec := PatternSpecificity(left.Pattern)
	rightSpec := PatternSpecificity(right.Pattern)
	if leftSpec != rightSpec {
		return leftSpec > rightSpec
	}
	leftLen := utf8.RuneCountInString(left.Pattern)
	rightLen := utf8.RuneCountInString(right.Pattern)
	if leftLen != rightLen {
		return leftLen > rightLen
	}
	if left.ChannelID != right.ChannelID {
		return left.ChannelID < right.ChannelID
	}
	if left.ID != right.ID {
		return left.ID < right.ID
	}
	return left.Pattern < right.Pattern
}

func patternRuleMatchesBefore(left, right PatternRule) bool {
	return patternRulePrecedes(left, right)
}

func clonePatternRule(rule PatternRule) PatternRule {
	if rule.ContextTiers != nil {
		rule.ContextTiers = append([]ContextTier(nil), rule.ContextTiers...)
	}
	if rule.ModeSchedules != nil {
		modeSchedules := make(map[Mode]Schedule, len(rule.ModeSchedules))
		for mode, schedule := range rule.ModeSchedules {
			schedule.ContextTiers = append([]ContextTier(nil), schedule.ContextTiers...)
			modeSchedules[mode] = schedule
		}
		rule.ModeSchedules = modeSchedules
	}
	return rule
}
