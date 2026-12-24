import { SegmentedControl, SegmentedControlItem, Stack, StackItem, TextInput } from '@astryxdesign/core'
import { useId } from 'react'

import { useT } from '../app/i18n'
import type { ProxyConfiguredMode, ProxyViewDto } from '@shared/control/types'
import { proxyDraftState, proxyPlaceholderURL } from '@shared/control/resources/proxy'
import { monoInputStyle } from './mono-input-style'

export function ProxyOverrideControl({
  base,
  mode,
  endpoint,
  disabled = false,
  onModeChange,
  onEndpointChange,
}: {
  /** Saved baseline — derives the placeholder URL and validity state. */
  base: ProxyViewDto
  mode: ProxyConfiguredMode
  endpoint: string
  disabled?: boolean
  onModeChange: (value: ProxyConfiguredMode) => void
  onEndpointChange: (value: string) => void
}) {
  const t = useT()
  const inputId = `${useId()}-proxy-url`

  // `inherit` is expressed by the outer override/restore toggle; only the two
  // explicit override modes appear here.
  const error = proxyDraftState(base, mode, endpoint).invalid
    ? t('common.proxy.invalid')
    : undefined
  const placeholder = proxyPlaceholderURL(base) ?? t('common.proxy.placeholder')

  return (
    <Stack direction="horizontal" wrap="wrap" align="center" gap={2}>
      <SegmentedControl
        value={mode === 'custom' ? 'custom' : 'direct'}
        label={t('common.proxy.modeLabel')}
        size="sm"
        isDisabled={disabled}
        onChange={(value) => {
          if (!disabled && (value === 'direct' || value === 'custom')) onModeChange(value)
        }}
      >
        <SegmentedControlItem value="direct" label={t('common.proxy.mode.direct')} />
        <SegmentedControlItem value="custom" label={t('common.proxy.mode.custom')} />
      </SegmentedControl>

      {mode === 'custom' && (
        <StackItem size="fill">
          <TextInput
            id={inputId}
            controlStyle={monoInputStyle}
            value={endpoint}
            label={t('common.proxy.urlLabel')}
            isLabelHidden
            placeholder={placeholder}
            size="sm"
            autoComplete="off"
            hasAutoCorrect={false}
            hasSpellCheck={false}
            isDisabled={disabled}
            status={error === undefined ? undefined : { type: 'error', message: error }}
            statusVariant="tooltip"
            onChange={onEndpointChange}
          />
        </StackItem>
      )}
    </Stack>
  )
}
