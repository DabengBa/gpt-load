import * as stylex from '@stylexjs/stylex'
import { Banner, Text } from '@astryxdesign/core'
import type { ReactNode } from 'react'

type InlineNoticeTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger'
type InlineNoticeAppearance = 'default' | 'hint' | 'ledger' | 'ledger-hint' | 'auth'

export interface InlineNoticeProps {
  tone?: InlineNoticeTone
  appearance?: InlineNoticeAppearance
  glyph?: string
  action?: ReactNode
  children?: ReactNode
}

const styles = stylex.create({
  base: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: 'var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'transparent',
    borderRadius: 'var(--radius-control)',
    paddingBlock: '9px',
    paddingInline: '10px',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  glyph: {
    display: 'grid',
    width: '18px',
    height: '18px',
    flexShrink: 0,
    placeItems: 'center',
    fontWeight: 600,
    lineHeight: 1,
  },
  message: {
    minWidth: 0,
    flexGrow: 1,
  },
  action: {
    display: 'inline-flex',
    flexShrink: 0,
    alignItems: 'center',
    alignSelf: 'flex-start',
  },
  toneInfo: {
    borderColor: 'var(--color-border-subtle)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
  },
  toneNeutral: {
    borderColor: 'var(--color-border-subtle)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
  },
  toneSuccess: {
    borderColor: 'var(--color-success)',
    backgroundColor: 'var(--color-success-bg)',
    color: 'var(--color-success)',
  },
  toneWarning: {
    borderColor: 'var(--color-warning)',
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
  },
  toneDanger: {
    borderColor: 'var(--color-danger)',
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
  },
  appearanceHint: {
    gap: '6px',
    borderWidth: 0,
    backgroundColor: 'transparent',
    padding: 0,
    fontSize: 'var(--text-sm)',
  },
  appearanceHintGlyph: {
    width: '14px',
    height: '14px',
  },
  hintInfo: {
    color: 'var(--color-action)',
  },
  hintNeutral: {
    color: 'var(--color-text-muted)',
  },
  appearanceLedger: {
    borderRadius: 'var(--radius-inner)',
    paddingBlock: '9px',
    paddingInline: '11px',
    fontSize: 'var(--text-sm)',
    lineHeight: 1.55,
  },
  ledgerGlyph: {
    width: '17px',
    height: '17px',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'currentColor',
    borderRadius: 'var(--radius-full)',
    fontFamily: 'var(--font-serif)',
    fontSize: 'var(--text-sm)',
    fontWeight: 700,
  },
  ledgerInfo: {
    borderColor: 'color-mix(in srgb, var(--color-action) 33%, var(--color-border-subtle))',
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
  },
  ledgerWarning: {
    borderColor: 'color-mix(in srgb, var(--color-warning) 36%, var(--color-border-subtle))',
  },
  ledgerDanger: {
    borderColor: 'color-mix(in srgb, var(--color-danger) 32%, var(--color-border-subtle))',
  },
  appearanceLedgerHint: {
    gap: 'var(--space-2)',
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'var(--color-text-faint)',
    padding: 0,
    fontSize: 'var(--text-meta)',
    lineHeight: 1.6,
  },
  appearanceAuth: {
    gap: 0,
    borderColor: 'color-mix(in srgb, var(--color-danger) 34%, var(--color-border-subtle))',
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
    paddingBlock: '8px',
    paddingInline: '10px',
    fontSize: 'var(--text-label-xs)',
    lineHeight: 1.55,
  },
  authGlyphHidden: {
    display: 'none',
  },
})

const toneStyles = {
  neutral: styles.toneNeutral,
  info: styles.toneInfo,
  success: styles.toneSuccess,
  warning: styles.toneWarning,
  danger: styles.toneDanger,
} as const

/** Ordered stylex props for the non-default notice appearances. */
function appearanceStyles(appearance: InlineNoticeAppearance, tone: InlineNoticeTone) {
  return [
    toneStyles[tone],
    appearance === 'hint' && styles.appearanceHint,
    appearance === 'ledger' && styles.appearanceLedger,
    appearance === 'ledger-hint' && styles.appearanceLedgerHint,
    appearance === 'auth' && styles.appearanceAuth,
    appearance === 'hint' && tone === 'info' && styles.hintInfo,
    appearance === 'hint' && tone === 'neutral' && styles.hintNeutral,
    appearance === 'ledger' && tone === 'info' && styles.ledgerInfo,
    appearance === 'ledger' && tone === 'warning' && styles.ledgerWarning,
    appearance === 'ledger' && tone === 'danger' && styles.ledgerDanger,
  ]
}

function glyphStyles(appearance: InlineNoticeAppearance) {
  return [
    appearance === 'hint' && styles.appearanceHintGlyph,
    (appearance === 'ledger' || appearance === 'ledger-hint') && styles.ledgerGlyph,
    appearance === 'auth' && styles.authGlyphHidden,
  ]
}

const defaultGlyph: Record<InlineNoticeTone, string> = {
  success: '✓',
  danger: '▲',
  warning: '▲',
  neutral: 'i',
  info: 'i',
}

function DefaultBanner({
  tone,
  soft,
  glyph,
  action,
  children,
}: {
  tone: InlineNoticeTone
  soft: boolean
  glyph: string | undefined
  action: ReactNode
  children: ReactNode
}) {
  return (
    <Banner
      status={tone === 'danger' ? 'error' : tone === 'neutral' ? 'info' : tone}
      role={soft ? 'status' : 'alert'}
      aria-live={soft ? 'polite' : 'assertive'}
      aria-atomic="true"
      title={children}
      icon={<Text as="span" type="inherit" aria-hidden="true">{glyph ?? defaultGlyph[tone]}</Text>}
      endContent={action}
    />
  )
}

function StyledNotice({
  tone,
  soft,
  appearance,
  glyph,
  action,
  children,
}: {
  tone: InlineNoticeTone
  soft: boolean
  appearance: Exclude<InlineNoticeAppearance, 'default'>
  glyph: string | undefined
  action: ReactNode
  children: ReactNode
}) {
  return (
    <Text as="div" type="inherit" display="block"
      xstyle={[styles.base, ...appearanceStyles(appearance, tone)]}
      role={soft ? 'status' : 'alert'}
      aria-live={soft ? 'polite' : 'assertive'}
      aria-atomic="true"
    >
      <Text as="span" type="inherit" xstyle={[styles.glyph, ...glyphStyles(appearance)]} aria-hidden="true">
        {glyph ?? defaultGlyph[tone]}
      </Text>
      <Text as="span" type="inherit" xstyle={styles.message}>{children}</Text>
      {action !== undefined && <Text as="span" type="inherit" xstyle={styles.action}>{action}</Text>}
    </Text>
  )
}

/**
 * Astryx counterpart of classic InlineFeedback (minus the `toast` appearance —
 * transient toasts go through the app toast host instead). Same tone → ARIA
 * mapping: soft tones announce politely via role=status, warning/danger use
 * role=alert.
 */
export function InlineNotice({
  tone = 'info',
  appearance = 'default',
  glyph,
  action,
  children,
}: InlineNoticeProps) {
  const soft = tone === 'neutral' || tone === 'info' || tone === 'success'

  if (appearance === 'default') {
    return (
      <DefaultBanner tone={tone} soft={soft} glyph={glyph} action={action}>
        {children}
      </DefaultBanner>
    )
  }

  return (
    <StyledNotice tone={tone} soft={soft} appearance={appearance} glyph={glyph} action={action}>
      {children}
    </StyledNotice>
  )
}
