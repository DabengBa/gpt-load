import type { CSSProperties } from 'react'

// TextInput's native control resolves its font and size from Astryx body tokens.
export const monoInputStyle = {
  '--font-family-body': 'var(--font-family-code)',
  '--text-body-size': 'var(--text-code-size)',
  fontSize: 'var(--text-code-size)',
} as CSSProperties
