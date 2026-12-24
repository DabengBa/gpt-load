import type { CSSProperties } from 'react'

// TextInput's native control resolves its font and size from Astryx body tokens.
export const monoInputStyle = {
  '--font-family-body': 'var(--font-mono)',
  '--text-body-size': 'var(--text-input-mono-size)',
  fontSize: 'var(--text-input-mono-size)',
} as CSSProperties
