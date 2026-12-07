import type { CSSProperties } from 'react'

// TextInput's native control resolves its font from the Astryx body-font token.
export const monoInputStyle = {
  '--font-family-body': 'var(--font-mono)',
} as CSSProperties
