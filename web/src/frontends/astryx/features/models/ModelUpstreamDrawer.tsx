import {
  Banner,
  Button,
  Card,
  Code,
  EmptyState,
  Grid,
  Heading,
  Icon,
  Skeleton,
  Stack,
  Text,
} from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, TriangleAlert, Zap } from 'lucide-react'
import { useImperativeHandle, type Ref } from 'react'
import { useIntl } from 'react-intl'

import { controlQueryKeys } from '@shared/control/query-keys'
import {
  getUpstreamModelDetail,
  type UpstreamModelDetailDto,
} from '@shared/control/resources/models'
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
import { useStableLoading } from '../../app/collection-loading'
import { useMediaQuery } from '../../app/use-media-query'
import { useModelPriceEditor } from './use-model-price-editor'
import { useModelPriceSync } from './use-model-price-sync'
import { ChannelIcon } from '../../components/ChannelIcon'
import { CopyButton } from '../../components/CopyButton'
import { DetailPanel } from '../../components/DetailPanel'
import { ModelPriceCatalogPicker } from './ModelPriceCatalogPicker'
import { ModelPriceMatrix } from './ModelPriceMatrix'
import { ModelPriceResetDialog } from './ModelPriceResetDialog'
import { ModelPriceSlotsEditor } from './ModelPriceSlotsEditor'
import { ModelPriceStatusBadge } from './ModelPriceStatusBadge'

export interface ModelUpstreamDrawerHandle {
  requestClose: () => Promise<void>
  confirmDiscardSwitch: () => Promise<boolean>
  runWithoutPrompt: <T>(navigate: () => Promise<T>) => Promise<T>
  discardChanges: () => void
  hasUnsavedChanges: () => boolean
}

const placeholderPrice: UpstreamModelDetailDto['price'] = {
  id: 0,
  channel_id: '',
  channel_name: '',
  channel_mark: '',
  channel_icon: '',
  model_id: '',
  prices: { input: null, output: null, cache_read: null, cache_write: null },
  mode_schedules: {},
  pricing_status: 'pending',
  method: null,
  matched_provider_id: null,
  match_source: null,
  referenced: false,
  reference_count: 0,
  reference_group_count: 0,
  context_tiers: [],
  updated_at_ms: 0,
  can_reset: false,
  can_delete: false,
}

function UpstreamDrawerBody({
  t,
  intl,
  price,
  detail,
  editor,
  priceSync,
}: {
  t: ReturnType<typeof useT>
  intl: ReturnType<typeof useIntl>
  price: UpstreamModelDetailDto['price']
  detail: UpstreamModelDetailDto
  editor: ReturnType<typeof useModelPriceEditor>
  priceSync: ReturnType<typeof useModelPriceSync>
}) {
  const controller = editor.controller
  const snapshot = editor.snapshot
  const syncSnapshot = priceSync.snapshot
  const draft = snapshot.draft
  const errors = snapshot.errors
  const pending = snapshot.pending
  const failure = snapshot.failure
  const changed = snapshot.changed
  const hasFastSchedule = Boolean(price.mode_schedules.fast)
  const fastDraft = draft.modeSchedules.fast?.base ?? {
    input: '',
    output: '',
    cache_read: '',
    cache_write: '',
  }
  const fastErrors = errors.modeSchedules.fast?.base ?? {}
  const channelName = price.channel_name.trim() || price.channel_id || '—'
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

  function applyCatalogCandidate(candidate: ModelPriceCatalogCandidateDto) {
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
  const narrow = useMediaQuery('(max-width: 620px)')
  return (
    <Stack direction="vertical" gap={4} paddingBlock={3}>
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
        <ModelPriceCatalogPicker disabled={pending} onApply={applyCatalogCandidate} />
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
                      : t('models.drawer.directMapping', {
                          model: association.client_model,
                        })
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
    </Stack>
  )
}

export function ModelUpstreamDrawer({
  isOpen,
  priceId,
  onClose,
  ref,
}: {
  isOpen: boolean
  priceId: number | null
  onClose: () => void
  ref?: Ref<ModelUpstreamDrawerHandle>
}) {
  const t = useT()
  const intl = useIntl()
  const { apiClient } = useAppServices()

  const detailQuery = useQuery({
    queryKey: controlQueryKeys.models.detail(priceId ?? 0),
    queryFn: ({ signal }) => getUpstreamModelDetail(apiClient, priceId as number, signal),
    enabled: isOpen && priceId !== null,
  })
  const initialLoading = useStableLoading(isOpen && detailQuery.isPending)
  const detail = detailQuery.data

  /**
   * 编辑器需要一个稳定的价格引用;详情未就绪时用占位行,
   * 待数据到达后控制器内部的 setRow 会按 id 重建草稿。
   */
  const price = detail?.price ?? placeholderPrice
  const editor = useModelPriceEditor(price)
  const priceSync = useModelPriceSync()
  const controller = editor.controller
  const snapshot = editor.snapshot
  const pending = snapshot.pending
  const changed = snapshot.changed

  const { titleAdornment, contextNotice, footer } = (() => {
    const titleAdornment = detail ? (
      <CopyButton
        key={priceId ?? undefined}
        value={detail.model_id}
        label={t('models.drawer.copyModel', { model: detail.model_id })}
        successLabel={t('models.drawer.copySucceeded')}
        failureLabel={t('models.drawer.copyFailed')}
      />
    ) : undefined
    const contextNotice = detail ? (
      <>
        {t('models.drawer.contextImpact', {
          clients: detail.client_model_count,
          groups: detail.group_count,
        })}{' '}
        {t('models.drawer.saveScope')}
      </>
    ) : undefined
    const footer = detail ? (
      <Stack direction="horizontal" align="center" justify="between" gap={2} width="100%">
        {price.can_reset ? (
          <ModelPriceResetDialog
            row={price}
            action="reset"
            disabled={pending || changed}
            onCompleted={() => controller.cancel()}
          />
        ) : (
          <Stack as="span" />
        )}
        <Stack direction="horizontal" align="center" gap={2}>
          <Button
            variant="secondary"
            size="sm"
            isDisabled={pending || !changed}
            label={t('common.cancel')}
            onClick={() => controller.cancel()}
          />
          <Button
            size="sm"
            isLoading={pending}
            isDisabled={!snapshot.canSave}
            label={t('modelPrices.matrix.save')}
            onClick={() => controller.requestSave()}
          />
        </Stack>
      </Stack>
    ) : undefined
    return { titleAdornment: titleAdornment, contextNotice, footer }
  })()

  async function requestClose(): Promise<void> {
    if (!(await editor.confirmDiscardSwitch())) return
    controller.cancel()
    onClose()
  }

  useImperativeHandle(ref, () => ({
    requestClose,
    confirmDiscardSwitch: editor.confirmDiscardSwitch,
    runWithoutPrompt: editor.runWithoutPrompt,
    discardChanges: () => controller.cancel(),
    hasUnsavedChanges: () => controller.hasChanged(),
  }))

  return (
    <DetailPanel
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) void requestClose()
      }}
      title={detail?.model_id ?? t('models.drawer.title')}
      width="wide"
      subtitle={
        detail
          ? t('models.drawer.impact', {
              clients: detail.client_model_count,
              groups: detail.group_count,
            })
          : t('models.drawer.description')
      }
      titleAdornment={titleAdornment}
      contextNotice={contextNotice}
      footer={footer}
    >
      {(isOpen && detailQuery.isPending) || initialLoading ? (
        <Stack direction="vertical" gap={3} paddingBlock={3} role="status" aria-label={t('models.drawer.loading')}>
          <Skeleton height={28} radius={2} />
          <Skeleton height={64} radius={2} />
          <Skeleton height={120} radius={2} />
          <Skeleton height={160} radius={2} />
          <Skeleton height={140} radius={2} />
        </Stack>
      ) : detailQuery.isError ? (
        <Stack direction="vertical" gap={4} paddingBlock={3}>
          <EmptyState
            title={t('models.drawer.loadFailed')}
            icon={<Icon icon={TriangleAlert} size="md" />}
            actions={
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={() => void detailQuery.refetch()}
              />
            }
          />
        </Stack>
      ) : detail ? (
        <UpstreamDrawerBody
          t={t}
          intl={intl}
          price={price}
          detail={detail}
          editor={editor}
          priceSync={priceSync}
        />
      ) : null}
      {editor.dialog}
    </DetailPanel>
  )
}
