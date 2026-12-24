import { TextInput, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { monoInputStyle } from '../../components/mono-input-style'

const numberInputStyles = stylex.create({
  numberInput: {
    display: 'inline-grid',
    gridTemplateColumns: 'minmax(0, 112px) auto',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
})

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
    <Text as="div" type="inherit" display="block" xstyle={numberInputStyles.numberInput}>
      <TextInput
        id={id}
        type="text"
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
    </Text>
  )
}
