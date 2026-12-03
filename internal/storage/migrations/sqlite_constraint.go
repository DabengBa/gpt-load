package migrations

import (
	"fmt"
	"strings"

	"gorm.io/gorm"
)

// sqliteNamedCheckExpression returns the expression of the CHECK constraint
// with the given name from a SQLite table definition. Reading the named
// constraint itself (instead of scanning the whole CREATE TABLE statement)
// prevents unrelated or same-name tautologies from satisfying validation.
func sqliteNamedCheckExpression(db *gorm.DB, table, constraint string) (string, error) {
	if strings.EqualFold(db.Dialector.Name(), "sqlite") {
		var ddl string
		if err := db.Raw("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", table).Scan(&ddl).Error; err != nil {
			return "", fmt.Errorf("inspect %s constraint %q: %w", table, constraint, err)
		}
		expression, ok := findSQLiteNamedCheckExpression(ddl, constraint)
		if !ok {
			return "", fmt.Errorf("%s constraint %q CHECK expression is missing", table, constraint)
		}
		return expression, nil
	}
	return "", fmt.Errorf("unsupported named check driver %q", db.Dialector.Name())
}

// sqliteCanonicalCheckExpression extracts the CHECK expression from a canonical
// column definition such as "BIGINT CONSTRAINT name CHECK (column >= 0)".
func sqliteCanonicalCheckExpression(definition string) (string, error) {
	expression, ok := findSQLiteCheckExpression(definition)
	if !ok {
		return "", fmt.Errorf("canonical definition %q has no CHECK expression", definition)
	}
	return expression, nil
}

func findSQLiteNamedCheckExpression(ddl, constraint string) (string, bool) {
	needle := strings.ToLower(constraint)
	for searchFrom := 0; ; {
		index := strings.Index(strings.ToLower(ddl[searchFrom:]), "constraint")
		if index < 0 {
			return "", false
		}
		index += searchFrom
		searchFrom = index + len("constraint")
		name, after, ok := sqliteIdentifierAt(ddl, searchFrom)
		if !ok || !strings.EqualFold(name, needle) {
			continue
		}
		expression, ok := findSQLiteCheckExpression(ddl[after:])
		return expression, ok
	}
}

func findSQLiteCheckExpression(definition string) (string, bool) {
	lower := strings.ToLower(definition)
	index := strings.Index(lower, "check")
	if index < 0 {
		return "", false
	}
	rest := definition[index+len("check"):]
	open := strings.Index(rest, "(")
	if open < 0 {
		return "", false
	}
	depth := 0
	var quote byte
	for i := open; i < len(rest); i++ {
		ch := rest[i]
		if quote != 0 {
			if ch == quote {
				if i+1 < len(rest) && rest[i+1] == quote {
					i++
					continue
				}
				quote = 0
			}
			continue
		}
		switch ch {
		case '\'', '"', '`':
			quote = ch
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return rest[open+1 : i], true
			}
		}
	}
	return "", false
}

func sqliteIdentifierAt(value string, offset int) (string, int, bool) {
	for offset < len(value) && isSQLiteSpace(value[offset]) {
		offset++
	}
	if offset >= len(value) {
		return "", offset, false
	}
	if value[offset] == '"' || value[offset] == '`' {
		quote := value[offset]
		offset++
		start := offset
		for offset < len(value) && value[offset] != quote {
			offset++
		}
		if offset >= len(value) {
			return "", offset, false
		}
		return value[start:offset], offset + 1, true
	}
	start := offset
	for offset < len(value) && !isSQLiteSpace(value[offset]) && value[offset] != '(' {
		offset++
	}
	if start == offset {
		return "", offset, false
	}
	return value[start:offset], offset, true
}

func isSQLiteSpace(ch byte) bool {
	return ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t'
}

func normalizeSQLiteExpression(expression string) string {
	var builder strings.Builder
	for _, ch := range strings.ToLower(expression) {
		switch ch {
		case ' ', '\n', '\r', '\t', '"', '`':
			continue
		default:
			builder.WriteRune(ch)
		}
	}
	return builder.String()
}

func canonicalCheckMatches(db *gorm.DB, table, constraint, canonicalDefinition string) error {
	actual, err := sqliteNamedCheckExpression(db, table, constraint)
	if err != nil {
		return err
	}
	expected, err := sqliteCanonicalCheckExpression(canonicalDefinition)
	if err != nil {
		return fmt.Errorf("%s.%s canonical CHECK: %w", table, constraint, err)
	}
	if normalizeSQLiteExpression(actual) != normalizeSQLiteExpression(expected) {
		return fmt.Errorf("%s.%s constraint has invalid bounds", table, constraint)
	}
	return nil
}
