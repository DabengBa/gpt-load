import { Banner, Stack, StackItem, Text } from '@astryxdesign/core'
import type { ReactNode } from 'react'

type InlineNoticeTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger'
type InlineNoticeAppearance = 'default' | 'hint' | 'ledger' | 'ledger-hint' | 'auth'

export interface InlineNoticeProps {
  id?: string
  tone?: InlineNoticeTone
  appearance?: InlineNoticeAppearance
  glyph?: string
  action?: ReactNode
  children?: ReactNode
}

const defaultGlyph: Record<InlineNoticeTone, string> = {
  success: '✓',
  danger: '▲',
  warning: '▲',
  neutral: 'i',
  info: 'i',
}

const bannerStatusByTone: Record<InlineNoticeTone, 'info' | 'success' | 'warning' | 'error'> = {
  success: 'success',
  danger: 'error',
  warning: 'warning',
  neutral: 'info',
  info: 'info',
}

type InlineNoticeRenderProps = InlineNoticeProps & {
  tone: InlineNoticeTone
  soft: boolean
}

function InlineHint({
  id,
  tone,
  appearance,
  glyph,
  action,
  children,
  soft,
}: InlineNoticeRenderProps) {
  const color = appearance === 'hint' && tone === 'info' ? 'accent' : 'secondary'
  return (
    <Stack
      id={id}
      direction="horizontal"
      align="start"
      gap={2}
      role={soft ? 'status' : 'alert'}
      aria-live={soft ? 'polite' : 'assertive'}
      aria-atomic="true"
    >
      <Text as="span" type="supporting" color={color} aria-hidden="true">
        {glyph ?? defaultGlyph[tone]}
      </Text>
      <StackItem size="fill">
        <Text as="span" type="supporting" color={color}>
          {children}
        </Text>
      </StackItem>
      {action}
    </Stack>
  )
}

function InlineBanner({
  id,
  tone,
  appearance,
  glyph,
  action,
  children,
  soft,
}: InlineNoticeRenderProps) {
  return (
    <Banner
      id={id}
      status={bannerStatusByTone[tone]}
      role={soft ? 'status' : 'alert'}
      aria-live={soft ? 'polite' : 'assertive'}
      aria-atomic="true"
      title={children}
      icon={
        appearance === 'auth' ? undefined : (
          <Text as="span" type="inherit" aria-hidden="true">
            {glyph ?? defaultGlyph[tone]}
          </Text>
        )
      }
      endContent={action}
    />
  )
}

/**
 * Notice primitive backed by Astryx `Banner` for boxed notices (`default`,
 * `ledger`, `auth`) and `Stack` + `Text` for borderless inline hints (`hint`,
 * `ledger-hint`). Keeps tone → ARIA live-region semantics: soft tones announce
 * politely via `role="status"`, while `warning`/`danger` use `role="alert"`.
 */
export function InlineNotice({
  id,
  tone = 'info',
  appearance = 'default',
  glyph,
  action,
  children,
}: InlineNoticeProps) {
  const soft = tone === 'neutral' || tone === 'info' || tone === 'success'
  const props = { id, tone, appearance, glyph, action, children, soft }
  if (appearance === 'hint' || appearance === 'ledger-hint') {
    return <InlineHint {...props} />
  }
  return <InlineBanner {...props} />
}
