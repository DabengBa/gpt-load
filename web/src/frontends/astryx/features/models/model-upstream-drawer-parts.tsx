import { Banner, Button, Card, Code, Grid, Heading, Icon, Stack, Text } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, Zap } from 'lucide-react'
import { useIntl } from 'react-intl'

import type { UpstreamModelDetailDto } from '@shared/control/resources/models'
import {
  previewModelPriceMatch,
  type ModelPriceCatalogCandidateDto,
} from '@shared/control/resources/model-prices'
import { createUUID } from '@shared/lib/uuid'
import { formatLocalInstant } from '@shared/lib/format'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useAppServices } from '../../app/services'
import { useMediaQuery } from '../../app/use-media-query'
import { ChannelIcon } from '../../components/ChannelIcon'
import type { useModelPriceEditor } from './use-model-price-editor'
import type { useModelPriceSync } from './use-model-price-sync'
import { ModelPriceCatalogPicker } from './ModelPriceCatalogPicker'
import { ModelPriceMatrix } from './ModelPriceMatrix'
import { ModelPriceSlotsEditor } from './ModelPriceSlotsEditor'
import { ModelPriceStatusBadge } from './ModelPriceStatusBadge'

type T = ReturnType<typeof useT>
type Intl = ReturnType<typeof useIntl>
type Editor = ReturnType<typeof useModelPriceEditor>
type PriceSync = ReturnType<typeof useModelPriceSync>
type Price = UpstreamModelDetailDto['price']

export function UpstreamDrawerBody({
  t,
  intl,
  price,
  detail,
  editor,
  priceSync,
}: {
  t: T
  intl: Intl
  price: Price
  detail: UpstreamModelDetailDto
  editor: Editor
  priceSync: PriceSync
}) {
  return (
    <Stack direction="vertical" gap={4} paddingBlock={3}>
      <UpstreamDrawerIdentitySection t={t} intl={intl} price={price} detail={detail} />
      <UpstreamDrawerSyncSection t={t} editor={editor} priceSync={priceSync} />
      <UpstreamDrawerPricingSection t={t} price={price} detail={detail} editor={editor} />
      <UpstreamDrawerRelationshipsSection t={t} price={price} detail={detail} />
    </Stack>
  )
}

function UpstreamDrawerSyncSection({
  t,
  editor,
  priceSync,
}: {
  t: T
  editor: Editor
  priceSync: PriceSync
}) {
  const syncSnapshot = priceSync.snapshot
  const pending = editor.snapshot.pending
  const changed = editor.snapshot.changed
  return (
    <>
      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
        <Button
          variant="secondary"
          size="sm"
          isLoading={syncSnapshot.pending}
          isDisabled={pending || changed}
          icon={<Icon icon={RefreshCw} size="sm" />}
          label={t('models.actions.sync')}
          onClick={() => void priceSync.controller.run()}
        />
        <Text as="span" type="supporting" color="secondary">
          {t('models.drawer.syncScope')}
        </Text>
      </Stack>
      {syncSnapshot.succeeded && (
        <Banner status="success" role="status" title={t('models.sync.succeeded')} />
      )}
      {syncSnapshot.failed && (
        <Stack role="alert">
          <Banner
            status="error"
            title={t('models.sync.failed')}
            endContent={
              <Button
                variant="ghost"
                size="sm"
                isDisabled={pending || changed}
                label={t('common.retry')}
                onClick={() => void priceSync.controller.run()}
              />
            }
          />
        </Stack>
      )}
    </>
  )
}

function UpstreamDrawerIdentitySection({
  t,
  intl,
  price,
  detail,
}: {
  t: T
  intl: Intl
  price: Price
  detail: UpstreamModelDetailDto
}) {
  const narrow = useMediaQuery('(max-width: 620px)')
  const channelName = price.channel_name.trim() || price.channel_id || '—'
  return (
    <>
      <Card variant="muted" padding={2}>
        <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
          <ModelPriceStatusBadge
            price={price}
            providerName={detail.catalog_reference?.provider_name}
          />
          {price.updated_at_ms > 0 && (
            <Text as="span" type="supporting" color="secondary">
              {t('models.drawer.updatedAt')} {formatLocalInstant(price.updated_at_ms, intl.locale)}
            </Text>
          )}
        </Stack>
      </Card>
      <Grid columns={narrow ? 1 : 2} gap={2}>
        <Card variant="muted" padding={2}>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('models.drawer.pricingChannel')}
            </Text>
            <Stack direction="horizontal" align="center" gap={1} wrap="wrap">
              {(price.channel_icon || price.channel_mark) && (
                <ChannelIcon icon={price.channel_icon} mark={price.channel_mark} />
              )}
              <Text as="span" type="body">
                {channelName}
              </Text>
            </Stack>
          </Stack>
        </Card>
        <Card variant="muted" padding={2}>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('models.drawer.upstreamModel')}
            </Text>
            <Code>{detail.model_id}</Code>
          </Stack>
        </Card>
      </Grid>
      {price.reference_count > 1 && (
        <Banner
          status="warning"
          role="status"
          title={t('models.drawer.sharedImpact', {
            references: price.reference_count,
            clients: detail.client_model_count,
            groups: detail.group_count,
          })}
        />
      )}
    </>
  )
}

function applyCatalogCandidateToController(
  controller: Editor['controller'],
  hasFastSchedule: boolean,
  candidate: ModelPriceCatalogCandidateDto,
) {
  controller.setScheduleDraft(undefined, {
    base: {
      input: candidate.prices.input ?? '',
      output: candidate.prices.output ?? '',
      cache_read: candidate.prices.cache_read ?? '',
      cache_write: candidate.prices.cache_write ?? '',
    },
    tiers: candidate.context_tiers.map((tier) => ({
      key: createUUID(),
      threshold: String(tier.threshold_tokens),
      slots: {
        input: tier.prices.input ?? '',
        output: tier.prices.output ?? '',
        cache_read: tier.prices.cache_read ?? '',
        cache_write: tier.prices.cache_write ?? '',
      },
    })),
  })
  const fastCandidate = candidate.mode_schedules.fast
  if (hasFastSchedule && fastCandidate) {
    controller.setScheduleDraft('fast', {
      base: {
        input: fastCandidate.prices.input ?? '',
        output: fastCandidate.prices.output ?? '',
        cache_read: fastCandidate.prices.cache_read ?? '',
        cache_write: fastCandidate.prices.cache_write ?? '',
      },
      tiers: [],
    })
  }
}

function UpstreamDrawerPricingSection({
  t,
  price,
  detail,
  editor,
}: {
  t: T
  price: Price
  detail: UpstreamModelDetailDto
  editor: Editor
}) {
  const { apiClient } = useAppServices()
  const matchedPatternQuery = useQuery({
    queryKey: ['model-price-match-preview', price.channel_id, detail.model_id],
    queryFn: ({ signal }) =>
      previewModelPriceMatch(apiClient, price.channel_id, detail.model_id, signal),
    enabled:
      price.pricing_status === 'pending' && price.channel_id !== '' && detail.model_id !== '',
    staleTime: 30_000,
  })
  const matchedPattern =
    matchedPatternQuery.data?.match_kind === 'pattern'
      ? matchedPatternQuery.data.matched_pattern
      : null
  const controller = editor.controller
  const snapshot = editor.snapshot
  const draft = snapshot.draft
  const errors = snapshot.errors
  const pending = snapshot.pending
  const failure = snapshot.failure
  const hasFastSchedule = Boolean(price.mode_schedules.fast)
  const fastDraft = draft.modeSchedules.fast?.base ?? {
    input: '',
    output: '',
    cache_read: '',
    cache_write: '',
  }
  const fastErrors = errors.modeSchedules.fast?.base ?? {}
  return (
    <Stack as="section" direction="vertical" gap={2}>
      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
        <Heading level={3}>{t('models.drawer.prices')}</Heading>
        <Text as="span" type="supporting" color="secondary">
          {t('modelPrices.matrix.unit')}
        </Text>
      </Stack>
      {matchedPattern !== null && (
        <Banner
          status="warning"
          role="status"
          title={t('modelPrices.rules.patternMatchedBanner', { pattern: matchedPattern })}
        />
      )}
      <ModelPriceCatalogPicker
        disabled={pending}
        onApply={(candidate) =>
          applyCatalogCandidateToController(controller, hasFastSchedule, candidate)
        }
      />
      <ModelPriceMatrix
        modelId={detail.model_id}
        draft={draft}
        onDraftChange={(next) => controller.setScheduleDraft(undefined, next)}
        errors={errors}
        pending={pending}
        failure={failure}
        unpricedConfirmOpen={snapshot.unpricedConfirmOpen}
        onUnpricedConfirmOpenChange={(open) => controller.setUnpricedConfirmOpen(open)}
        onAddTier={() => controller.addTier()}
        onRemoveTier={(key) => controller.removeTier(key)}
        onConfirmUnpriced={() => controller.confirmUnpricedSave()}
      />
      {hasFastSchedule && (
        <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
          <Stack direction="horizontal" align="center" gap={1}>
            <Icon icon={Zap} size="xsm" />
            <Heading level={3}>{t('models.drawer.fastPrices')}</Heading>
          </Stack>
          <Text as="span" type="supporting" color="secondary">
            {t('modelPrices.matrix.unit')}
          </Text>
        </Stack>
      )}
      {hasFastSchedule && (
        <ModelPriceSlotsEditor
          draft={fastDraft}
          onDraftChange={(next) => {
            const schedule = draft.modeSchedules.fast
            if (schedule) controller.setScheduleDraft('fast', { ...schedule, base: next })
          }}
          errors={fastErrors}
          pending={pending}
          idPrefix="model-price-fast"
        />
      )}
    </Stack>
  )
}

function UpstreamDrawerRelationshipsSection({
  t,
  price,
  detail,
}: {
  t: T
  price: Price
  detail: UpstreamModelDetailDto
}) {
  const narrow = useMediaQuery('(max-width: 620px)')
  return (
    <Stack as="section" direction="vertical" gap={2}>
      <Heading level={3}>{t('models.drawer.relationships')}</Heading>
      <Text as="p" display="block" type="supporting" color="secondary">
        {t('models.drawer.relationshipsHelp', { count: price.reference_count })}
      </Text>
      <Stack as="ul" direction="vertical" gap={1}>
        {detail.associations.map((association) => (
          <Card
            key={`${association.client_model}:${association.group.id}`}
            variant="default"
            padding={2}
          >
            <Stack
              direction={narrow ? 'vertical' : 'horizontal'}
              align={narrow ? 'start' : 'center'}
              justify="between"
              gap={2}
            >
              <Stack
                direction="horizontal"
                align="center"
                gap={1}
                wrap="wrap"
                aria-label={
                  association.alias_applied
                    ? t('models.drawer.aliasMapping', {
                        client: association.client_model,
                        upstream: detail.model_id,
                      })
                    : t('models.drawer.directMapping', { model: association.client_model })
                }
              >
                <Code>{association.client_model}</Code>
                {association.alias_applied && (
                  <>
                    <Text as="span" type="supporting" color="secondary" aria-hidden>
                      →
                    </Text>
                    <Code>{detail.model_id}</Code>
                  </>
                )}
              </Stack>
              <Stack direction="horizontal" align="center" gap={1} wrap="wrap">
                <Text as="span" type="supporting" color="secondary">
                  {t('models.drawer.group')}
                </Text>
                <RouteLink to={`${pagePath('groups')}/${association.group.id}?tab=models`}>
                  {association.group.name}
                </RouteLink>
                {!association.group.enabled && (
                  <Text as="span" type="supporting" color="secondary">
                    {t('models.detail.groupDisabled')}
                  </Text>
                )}
              </Stack>
            </Stack>
          </Card>
        ))}
      </Stack>
    </Stack>
  )
}
