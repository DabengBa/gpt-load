import { Grid, Stack, TextInput } from '@astryxdesign/core'

import {
  modelPriceFields,
  type ModelPriceSlotDraft,
  type ModelPriceSlotErrors,
} from '@shared/domain/model-prices/model-price-form'

import { useT } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'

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
    <Stack gap={2}>
      <Grid columns={{ minWidth: 110, max: 4 }} gap={2}>
        {modelPriceFields.map((field) => (
          <TextInput
            key={field}
            id={`${idPrefix}-${field}`}
            label={t(`modelPrices.fields.${field}`)}
            size="sm"
            width="100%"
            value={draft[field]}
            isDisabled={pending}
            status={errors[field] ? { type: 'error' } : undefined}
            aria-describedby={errorID}
            inputMode="decimal"
            hasAutoCorrect={false}
            hasSpellCheck={false}
            onChange={(value) => onDraftChange({ ...draft, [field]: value })}
          />
        ))}
      </Grid>
      {errorMessages.length > 0 && (
        <InlineNotice id={errorID} tone="danger" appearance="hint">
          {errorMessages.join(' · ')}
        </InlineNotice>
      )}
    </Stack>
  )
}
