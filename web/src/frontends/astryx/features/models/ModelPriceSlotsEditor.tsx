import * as stylex from '@stylexjs/stylex'
import { TextInput, Text } from '@astryxdesign/core'

import {
  modelPriceFields,
  type ModelPriceSlotDraft,
  type ModelPriceSlotErrors,
} from '@shared/domain/model-prices/model-price-form'

import { useT } from '../../app/i18n'

const styles = stylex.create({
  slots: {
    display: 'grid',
    minWidth: 0,
    gridTemplateColumns: {
      default: 'repeat(4, minmax(0, 1fr))',
      '@media (max-width: 560px)': 'repeat(2, minmax(0, 1fr))',
    },
    gap: 'var(--space-1-75) var(--space-2)',
  },
  field: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-1)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  error: {
    gridColumn: '1 / -1',
    margin: 0,
    color: 'var(--color-danger)',
    fontSize: 'var(--text-label-xs)',
  },
})

export function ModelPriceSlotsEditor({
  draft,
  onDraftChange,
  errors,
  pending,
  idPrefix = 'model-price-slots',
}: {
  draft: ModelPriceSlotDraft
  onDraftChange: (next: ModelPriceSlotDraft) => void
  errors: ModelPriceSlotErrors
  pending: boolean
  idPrefix?: string
}) {
  const t = useT()

  const errorMessages = [
    ...new Set(
      modelPriceFields
        .map((field) =>
          errors[field] ? t(`modelPrices.matrix.errors.${errors[field]}`) : undefined,
        )
        .filter((message): message is string => Boolean(message)),
    ),
  ]
  const errorID = errorMessages.length > 0 ? `${idPrefix}-errors` : undefined

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.slots}>
      {modelPriceFields.map((field) => (
        <label key={field} {...stylex.props(styles.field)} htmlFor={`${idPrefix}-${field}`}>
          <Text as="span" type="inherit">{t(`modelPrices.fields.${field}`)}</Text>
          <TextInput
            id={`${idPrefix}-${field}`}
            label={t(`modelPrices.fields.${field}`)}
            isLabelHidden
            size="sm"
            value={draft[field]}
            isDisabled={pending}
            status={errors[field] ? { type: 'error' } : undefined}
            aria-describedby={errorID}
            inputMode="decimal"
            hasAutoCorrect={false}
            hasSpellCheck={false}
            onChange={(value) => onDraftChange({ ...draft, [field]: value })}
          />
        </label>
      ))}
      {errorMessages.length > 0 && (
        <Text as="p" display="block" xstyle={styles.error} id={errorID} role="alert">
          {errorMessages.join(' · ')}
        </Text>
      )}
    </Text>
  )
}
