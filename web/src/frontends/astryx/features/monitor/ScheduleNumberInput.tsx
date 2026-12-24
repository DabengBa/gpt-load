import * as stylex from '@stylexjs/stylex'
import { TextInput, VStack } from '@astryxdesign/core'
import type { JSX } from 'react'

const narrow = '@media (max-width: 767px)'
const touch = '@media (pointer: coarse)'

interface ScheduleNumberInputProps {
  id: string
  label: string
  value: string
  placeholder?: string
  invalid?: boolean
  invalidMessage?: string
  min?: number
  max?: number
  disabled?: boolean
  onChange: (value: string) => void
}

const styles = stylex.create({
  numberField: { display: 'grid', minWidth: 0, gap: 4 },
  control: {
    width: '100%',
    minWidth: 0,
    minHeight: { default: 32, [narrow]: 44, [touch]: 44 },
    paddingBlock: 0,
  },

  numericControl: { fontSize: 'inherit', fontVariantNumeric: 'tabular-nums' },
  compactControl: { textAlign: 'center' },
})

export function ScheduleNumberInput({
  id,
  label,
  value,
  placeholder,
  invalid,
  invalidMessage,
  min,
  max,
  disabled,
  compact = false,
  onChange,
}: ScheduleNumberInputProps & { compact?: boolean }): JSX.Element {
  return (
    <VStack xstyle={styles.numberField}>
      <StandardNumberInput
        id={id}
        label={label}
        value={value}
        placeholder={placeholder}
        invalid={invalid}
        invalidMessage={invalidMessage}
        min={min}
        max={max}
        disabled={disabled}
        compact={compact}
        onChange={onChange}
      />
    </VStack>
  )
}

function StandardNumberInput({
  id,
  label,
  value,
  placeholder,
  invalid,
  invalidMessage,
  min,
  max,
  disabled,
  compact = false,
  onChange,
}: ScheduleNumberInputProps & { compact?: boolean }): JSX.Element {
  const message =
    invalid === true
      ? `${invalidMessage} (${
          min !== undefined ? `${min}${max !== undefined ? `–${max}` : '+'}` : ''
        })`
      : undefined
  const numberValue = Number(value)

  return (
    <TextInput
      id={id}
      label={label}
      isLabelHidden
      value={value}
      placeholder={placeholder}
      isDisabled={disabled === true}
      status={invalid === true ? { type: 'error', message } : undefined}
      statusVariant="detached"
      inputMode="numeric"
      autoComplete="off"
      hasSpellCheck={false}
      role="spinbutton"
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value !== '' && Number.isFinite(numberValue) ? numberValue : undefined}
      aria-valuetext={value}
      size={compact ? 'sm' : undefined}
      data-input-inner
      controlXstyle={[styles.control, styles.numericControl, compact && styles.compactControl]}
      onChange={(next) => onChange(next)}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
        event.preventDefault()
        if (
          disabled ||
          !/^\d+$/.test(value) ||
          !Number.isSafeInteger(numberValue) ||
          (min !== undefined && numberValue < min) ||
          (max !== undefined && numberValue > max)
        )
          return
        const next = numberValue + (event.key === 'ArrowUp' ? 1 : -1)
        if (
          !Number.isSafeInteger(next) ||
          (min !== undefined && next < min) ||
          (max !== undefined && next > max)
        )
          return
        onChange(String(next))
      }}
    />
  )
}
