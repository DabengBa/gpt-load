import {
  Banner,
  Button,
  Card,
  Dialog,
  DialogHeader,
  Grid,
  Icon,
  IconButton,
  Layout,
  LayoutContent,
  LayoutFooter,
  Stack,
  StackItem,
  Text,
  TextInput,
} from '@astryxdesign/core'
import { Plus, X } from 'lucide-react'
import { useIntl } from 'react-intl'

import {
  modelPriceFields,
  tierDisplayOrder,
  type ModelPriceField,
  type ModelPriceScheduleDraft,
  type ModelPriceScheduleErrors,
} from '@shared/domain/model-prices/model-price-form'
import { formatInteger } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { useMediaQuery } from '../../app/use-media-query'

function dedupe(messages: (string | undefined)[]): string[] {
  return [...new Set(messages.filter((message): message is string => Boolean(message)))]
}

function ValidationErrors({ messages }: { messages: string[] }) {
  if (messages.length === 0) return null
  return <Banner status="error" title={messages.join(' · ')} />
}

type MatrixTranslation = ReturnType<typeof useT>

interface MatrixContext {
  t: MatrixTranslation
  intl: ReturnType<typeof useIntl>
  draft: ModelPriceScheduleDraft
  errors: ModelPriceScheduleErrors
  pending: boolean
  narrow: boolean
  onDraftChange: (next: ModelPriceScheduleDraft) => void
  onRemoveTier: (key: string) => void
  reorderTiers: () => void
  baseFieldError: (field: ModelPriceField) => string | undefined
  tierThresholdError: (key: string) => string | undefined
  tierSlotError: (key: string, field: ModelPriceField) => string | undefined
  tierErrors: (key: string) => string[]
}

function MatrixBaseRow({
  t,
  draft,
  errors,
  pending,
  tiered,
  narrow,
  onDraftChange,
  addTierAction,
}: Pick<MatrixContext, 't' | 'draft' | 'pending' | 'narrow' | 'onDraftChange'> & {
  errors: ModelPriceScheduleErrors
  tiered: boolean
  addTierAction: React.ReactNode
}) {
  const baseFieldError = (field: ModelPriceField): string | undefined => {
    const code = errors.base[field]
    return code ? t(`modelPrices.matrix.errors.${code}`) : undefined
  }
  return (
    <Card variant="default" padding={2}>
      <Stack
        direction={narrow ? 'vertical' : 'horizontal'}
        align={narrow ? 'stretch' : 'center'}
        gap={2}
      >
        {tiered && (
          <StackItem size="static">
            <Stack width={narrow ? '100%' : 84} role="group" aria-label={t('modelPrices.matrix.baseRow')}>
              <TextInput
                id="model-price-default"
                label={t('modelPrices.matrix.baseRow')}
                isLabelHidden={!narrow}
                size="sm"
                width="100%"
                value={t('modelPrices.matrix.baseRow')}
                isReadOnly
              />
            </Stack>
          </StackItem>
        )}
        <StackItem size="fill">
          <Grid
            columns={narrow ? 2 : 4}
            gap={2}
            role="group"
            aria-label={t('modelPrices.matrix.baseRow')}
          >
            {modelPriceFields.map((field) => (
              <TextInput
                key={field}
                id={`model-price-base-${field}`}
                label={t(`modelPrices.fields.${field}`)}
                isLabelHidden={!narrow}
                size="sm"
                width="100%"
                value={draft.base[field]}
                isDisabled={pending}
                status={baseFieldError(field) ? { type: 'error' } : undefined}
                inputMode="decimal"
                hasAutoCorrect={false}
                hasSpellCheck={false}
                onChange={(value) =>
                  onDraftChange({ ...draft, base: { ...draft.base, [field]: value } })
                }
              />
            ))}
          </Grid>
        </StackItem>
        {!tiered && (
          <StackItem size="static">
            <Stack direction="horizontal" align="center" gap={1}>
              {addTierAction}
            </Stack>
          </StackItem>
        )}
      </Stack>
    </Card>
  )
}

function MatrixTierRow({
  tier,
  index,
  context,
  addTierAction,
}: {
  tier: ModelPriceScheduleDraft['tiers'][number]
  index: number
  context: MatrixContext
  addTierAction: React.ReactNode
}) {
  const { t, draft, pending, narrow, onDraftChange, reorderTiers, tierThresholdError, tierSlotError } =
    context
  return (
    <Card variant="default" padding={2}>
      <Stack
        direction={narrow ? 'vertical' : 'horizontal'}
        align={narrow ? 'stretch' : 'center'}
        gap={2}
      >
        <StackItem size="static">
          <Stack
            direction="horizontal"
            align="center"
            justify="between"
            gap={2}
            width={narrow ? '100%' : 84}
            role="group"
            aria-label={t('modelPrices.matrix.thresholdColumn')}
          >
            <StackItem size="fill">
              <TextInput
                id={`model-price-tier-${tier.key}-threshold`}
                label={t('modelPrices.matrix.thresholdColumn')}
                isLabelHidden={!narrow}
                size="sm"
                width="100%"
                value={tier.threshold}
                isDisabled={pending}
                status={tierThresholdError(tier.key) ? { type: 'error' } : undefined}
                inputMode="numeric"
                hasAutoCorrect={false}
                hasSpellCheck={false}
                onChange={(value) =>
                  onDraftChange({
                    ...draft,
                    tiers: draft.tiers.map((item) =>
                      item.key === tier.key ? { ...item, threshold: value } : item,
                    ),
                  })
                }
                onBlur={reorderTiers}
              />
            </StackItem>
            {narrow && (
              <StackItem size="static">
                <Stack direction="horizontal" align="center" gap={1}>
                  <IconButton
                    variant="ghost"
                    size="sm"
                    isDisabled={pending}
                    label={t('modelPrices.matrix.removeTier')}
                    icon={<Icon icon={X} size="sm" />}
                    onClick={() => context.onRemoveTier(tier.key)}
                  />
                  {index === draft.tiers.length - 1 && addTierAction}
                </Stack>
              </StackItem>
            )}
          </Stack>
        </StackItem>
        <StackItem size="fill">
          <Grid
            columns={narrow ? 2 : 4}
            gap={2}
            role="group"
            aria-label={tier.threshold.trim() || t('modelPrices.matrix.thresholdColumn')}
          >
            {modelPriceFields.map((field) => (
              <TextInput
                key={field}
                id={`model-price-tier-${tier.key}-${field}`}
                label={t(`modelPrices.fields.${field}`)}
                isLabelHidden={!narrow}
                size="sm"
                width="100%"
                value={tier.slots[field]}
                isDisabled={pending}
                status={tierSlotError(tier.key, field) ? { type: 'error' } : undefined}
                inputMode="decimal"
                hasAutoCorrect={false}
                hasSpellCheck={false}
                onChange={(value) =>
                  onDraftChange({
                    ...draft,
                    tiers: draft.tiers.map((item) =>
                      item.key === tier.key
                        ? { ...item, slots: { ...item.slots, [field]: value } }
                        : item,
                    ),
                  })
                }
              />
            ))}
          </Grid>
        </StackItem>
        {!narrow && (
          <StackItem size="static">
            <Stack direction="horizontal" align="center" gap={1}>
              <IconButton
                variant="ghost"
                size="sm"
                isDisabled={pending}
                label={t('modelPrices.matrix.removeTier')}
                icon={<Icon icon={X} size="sm" />}
                onClick={() => context.onRemoveTier(tier.key)}
              />
              {index === draft.tiers.length - 1 && addTierAction}
            </Stack>
          </StackItem>
        )}
      </Stack>
    </Card>
  )
}

export function ModelPriceMatrix({
  modelId,
  draft,
  onDraftChange,
  errors,
  pending,
  failure,
  unpricedConfirmOpen,
  onUnpricedConfirmOpenChange,
  onAddTier,
  onRemoveTier,
  onConfirmUnpriced,
}: {
  modelId: string
  draft: ModelPriceScheduleDraft
  onDraftChange: (next: ModelPriceScheduleDraft) => void
  errors: ModelPriceScheduleErrors
  pending: boolean
  failure: string
  unpricedConfirmOpen: boolean
  onUnpricedConfirmOpenChange: (open: boolean) => void
  onAddTier: () => void
  onRemoveTier: (key: string) => void
  onConfirmUnpriced: () => void
}) {
  const t = useT()
  const intl = useIntl()
  const narrow = useMediaQuery('(max-width: 560px)')
  const tiered = draft.tiers.length > 0

  function reorderTiers(): void {
    onDraftChange({
      ...draft,
      tiers: [...draft.tiers].sort(
        (left, right) => tierDisplayOrder(left.threshold) - tierDisplayOrder(right.threshold),
      ),
    })
  }

  const baseFieldError = (field: ModelPriceField): string | undefined => {
    const code = errors.base[field]
    return code ? t(`modelPrices.matrix.errors.${code}`) : undefined
  }
  const tierThresholdError = (key: string): string | undefined => {
    const code = errors.tiers[key]?.threshold
    return code ? t(`modelPrices.matrix.errors.threshold_${code}`) : undefined
  }
  const tierSlotError = (key: string, field: ModelPriceField): string | undefined => {
    const code = errors.tiers[key]?.slots?.[field]
    return code ? t(`modelPrices.matrix.errors.${code}`) : undefined
  }

  const baseErrors = dedupe(modelPriceFields.map((field) => baseFieldError(field)))

  const tierErrors = (key: string): string[] => {
    const messages = [
      tierThresholdError(key),
      ...modelPriceFields.map((field) => tierSlotError(key, field)),
    ]
    if (errors.tiers[key]?.emptyTier === true) {
      messages.push(t('modelPrices.matrix.errors.tier_empty'))
    }
    return dedupe(messages)
  }

  const thresholdDescription = (value: string): string => {
    const threshold = tierDisplayOrder(value)
    if (Number.isFinite(threshold)) return formatInteger(threshold, intl.locale)
    return value.trim() || t('modelPrices.matrix.thresholdNotSet')
  }

  const tierRules = draft.tiers.map((tier, index) => ({
    key: tier.key,
    description: t('modelPrices.matrix.tierRule', {
      threshold: thresholdDescription(tier.threshold),
      tier: index + 1,
    }),
  }))

  const addTierAction = (
    <IconButton
      variant="ghost"
      size="sm"
      isDisabled={pending}
      label={t('modelPrices.matrix.addTier')}
      icon={<Icon icon={Plus} size="sm" />}
      onClick={onAddTier}
    />
  )

  const context: MatrixContext = {
    t,
    intl,
    draft,
    errors,
    pending,
    narrow,
    onDraftChange,
    onRemoveTier,
    reorderTiers,
    baseFieldError,
    tierThresholdError,
    tierSlotError,
    tierErrors,
  }

  return (
    <Stack direction="vertical" gap={3}>
      {failure && !unpricedConfirmOpen && (
        <Banner status="error" role="alert" title={failure} />
      )}

      <Stack direction="vertical" gap={2}>
        {!narrow && (
          <Stack direction="horizontal" align="end" gap={2} paddingInline={2} aria-hidden>
            {tiered && (
              <StackItem size="static">
                <Stack width={84}>
                  <Text as="span" type="supporting" color="secondary">
                    {t('modelPrices.matrix.thresholdColumn')}
                  </Text>
                </Stack>
              </StackItem>
            )}
            <StackItem size="fill">
              <Grid columns={4} gap={2}>
                {modelPriceFields.map((field) => (
                  <Text as="span" type="supporting" color="secondary" key={field}>
                    {t(`modelPrices.fields.${field}`)}
                  </Text>
                ))}
              </Grid>
            </StackItem>
          </Stack>
        )}

        <MatrixBaseRow
          t={t}
          draft={draft}
          errors={errors}
          pending={pending}
          tiered={tiered}
          narrow={narrow}
          onDraftChange={onDraftChange}
          addTierAction={addTierAction}
        />
        <ValidationErrors messages={baseErrors} />

        {draft.tiers.map((tier, index) => (
          <Stack direction="vertical" gap={1} key={tier.key}>
            <MatrixTierRow
              tier={tier}
              index={index}
              context={context}
              addTierAction={addTierAction}
            />
            <ValidationErrors messages={tierErrors(tier.key)} />
          </Stack>
        ))}
      </Stack>

      <Stack direction="vertical" gap={1}>
        <Text as="p" display="block" type="supporting" color="secondary">
          {t('modelPrices.matrix.oneHourRule')}
        </Text>
        {tierRules.length > 0 && (
          <Stack as="ul" direction="vertical" gap={1}>
            {tierRules.map((rule) => (
              <Stack as="li" key={rule.key}>
                <Text as="span" type="supporting" color="secondary">
                  {rule.description}
                </Text>
              </Stack>
            ))}
          </Stack>
        )}
      </Stack>

      <Dialog isOpen={unpricedConfirmOpen} onOpenChange={onUnpricedConfirmOpenChange} width={440}>
        <Layout
          header={
            <DialogHeader
              title={t('modelPrices.matrix.unpricedConfirm.title')}
              subtitle={t('modelPrices.matrix.unpricedConfirm.description', { model: modelId })}
              onOpenChange={onUnpricedConfirmOpenChange}
              hasDivider
            />
          }
          content={
            <LayoutContent>
              <Stack direction="vertical" gap={2}>
                {failure && <Banner status="error" role="alert" title={failure} />}
                <Banner
                  status="warning"
                  role="status"
                  title={t('modelPrices.matrix.unpricedConfirm.warning')}
                />
              </Stack>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <Button
                variant="secondary"
                size="sm"
                label={t('common.cancel')}
                onClick={() => onUnpricedConfirmOpenChange(false)}
              />
              <Button
                variant="destructive"
                size="sm"
                isLoading={pending}
                label={t('modelPrices.matrix.unpricedConfirm.confirm')}
                onClick={onConfirmUnpriced}
              />
            </LayoutFooter>
          }
        />
      </Dialog>
    </Stack>
  )
}
