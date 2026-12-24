import { Stack, Text, TextInput } from '@astryxdesign/core'
import { monoInputStyle } from '../../components/mono-input-style'

/**
 * Numeric draft editor — `TextInput` (text, not number) so `NaN` intermediate
 * states surface through `error` exactly like classic's `type="number"` +
 * CompactFieldError flow. `statusVariant="tooltip"` matches the compact
 * error affordance.
 */
export function SettingNumberInput({
  id,
  value,
  label,
  error,
  unit,
  min = '1',
  max = '9223372036',
  disabled,
  onChange,
}: {
  id: string
  /** Input text — use `numberText(draft.values[key])` or a local buffer. */
  value: string
  label: string
  error?: string
  unit: string
  min?: string
  max?: string
  disabled: boolean
  onChange: (value: string) => void
}) {
  const bounds = { min, max, step: '1' }
  return (
    <Stack direction="horizontal" align="center" gap={2}>
      <TextInput
        id={id}
        type="text"
        width={112}
        {...bounds}
        controlStyle={monoInputStyle}
        inputMode="numeric"
        hasAutoCorrect={false}
        hasSpellCheck={false}
        value={value}
        label={label}
        isLabelHidden
        size="sm"
        isDisabled={disabled}
        status={error === undefined ? undefined : { type: 'error', message: error }}
        statusVariant="tooltip"
        onChange={onChange}
      />
      <Text as="span" type="inherit" aria-hidden="true">{unit}</Text>
    </Stack>
  )
}
