import { Banner, Button, Card, HStack, StatusDot, Text, VStack } from '@astryxdesign/core'
import type * as stylex from '@stylexjs/stylex'
import type { ReactNode } from 'react'

type SaveBarStatus = 'idle' | 'saved' | 'error' | 'indeterminate'

export interface StickySaveBarProps {
  dirty: boolean
  pending: boolean
  status?: SaveBarStatus
  error?: string
  errorActionLabel?: string
  errorPlacement?: 'inline' | 'floating'
  appearance?: 'default' | 'ledger'
  alwaysVisible?: boolean
  compactOnMobile?: boolean
  onErrorAction?: () => void
  statusContent?: ReactNode
  actions?: ReactNode
  xstyle?: stylex.StyleXStyles
}

type VisualState = SaveBarStatus | 'saving' | 'dirty'

const stateToDotVariant: Record<VisualState, 'neutral' | 'warning' | 'success' | 'error'> = {
  idle: 'neutral',
  dirty: 'warning',
  saving: 'warning',
  saved: 'success',
  error: 'error',
  indeterminate: 'warning',
}

function resolveVisualState(
  status: SaveBarStatus,
  pending: boolean,
  dirty: boolean,
  error: string,
): VisualState {
  if (status === 'indeterminate') return 'indeterminate'
  if (pending) return 'saving'
  if (status === 'error' || error !== '') return 'error'
  if (dirty) return 'dirty'
  if (status === 'saved') return 'saved'
  return 'idle'
}

function SaveBarError({
  error,
  actionLabel,
  onAction,
}: {
  error: string
  actionLabel: string
  onAction?: () => void
}) {
  if (error === '') return null
  return (
    <VStack gap={2} role="alert">
      <Banner status="error" title={error} />
      {actionLabel !== '' && (
        <HStack>
          <Button variant="ghost" size="sm" label={actionLabel} onClick={onAction} />
        </HStack>
      )}
    </VStack>
  )
}

export function StickySaveBar({
  dirty,
  pending,
  status = 'idle',
  error = '',
  errorActionLabel = '',
  appearance = 'default',
  alwaysVisible = false,
  onErrorAction,
  statusContent,
  actions,
  xstyle,
}: StickySaveBarProps) {
  const visible = alwaysVisible || dirty || pending || status !== 'idle' || error !== ''
  if (!visible) return null

  const ledger = appearance === 'ledger'
  const visualState = resolveVisualState(status, pending, dirty, error)

  return (
    <VStack
      as="footer"
      paddingBlockStart={ledger ? 6 : 3}
      data-status={visualState}
      aria-busy={pending || undefined}
      xstyle={xstyle}
    >
      <Card padding={3}>
        <VStack gap={2}>
          <SaveBarError error={error} actionLabel={errorActionLabel} onAction={onErrorAction} />
          <HStack align="center" justify="between" wrap="wrap" gap={3}>
            <HStack align="center" gap={2} aria-live="polite">
              {ledger && (
                <StatusDot variant={stateToDotVariant[visualState]} label={visualState} />
              )}
              <Text as="span" type="supporting" color="secondary">
                {statusContent}
              </Text>
            </HStack>
            {actions !== undefined && actions !== null && (
              <HStack align="center" wrap="wrap" gap={2}>
                {actions}
              </HStack>
            )}
          </HStack>
        </VStack>
      </Card>
    </VStack>
  )
}
