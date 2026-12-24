import * as stylex from '@stylexjs/stylex'
import {
  Button,
  EmptyState,
  Skeleton,
  Icon,
  Heading,
  VStack,
  Text,
  HStack,
  Stack,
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

const DRAWER_NARROW = '@media (max-width: 620px)'

const styles = stylex.create({
  body: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
    paddingBlock: 'var(--space-3-5)',
  },
  meta: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1) var(--space-2-5)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 'var(--space-2)',
    paddingInline: 'var(--space-2-5)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
  },
  identity: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      [DRAWER_NARROW]: 'minmax(0, 1fr)',
    },
    gap: 'var(--space-2)',
    margin: 0,
  },
  identityItem: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-1)',
    borderInlineStartWidth: 2,
    borderInlineStartStyle: 'solid',
    borderInlineStartColor: 'var(--color-border-control)',
    paddingInlineStart: 'var(--space-2)',
  },
  identityTerm: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  identityValue: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'baseline',
    flexWrap: 'wrap',
    gap: 'var(--space-1)',
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
  },
  identityCode: {
    color: 'var(--color-text)',
    fontSize: 'var(--text-label-xs)',
    overflowWrap: 'anywhere',
  },
  channelIcon: {
    alignSelf: 'center',
    flex: 'none',
    fontSize: 'var(--text-body)',
  },
  channelName: {
    color: 'var(--color-text)',
    fontSize: 'var(--text-body)',
  },
  faint: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  warningBanner: {
    borderRadius: 'var(--radius-control, 6px)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-warning)',
    backgroundColor:
      'var(--color-warning-bg, color-mix(in srgb, var(--color-warning) 12%, transparent))',
    padding: '9px 12px',
    fontSize: 'var(--text-meta)',
  },
  syncRow: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
  },
  syncScope: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  banner: {
    borderRadius: 'var(--radius-control, 6px)',
    borderWidth: 1,
    borderStyle: 'solid',
    padding: '9px 12px',
    display: 'flex',
    alignItems: 'center',
    gap: '10px',
    fontSize: 'var(--text-meta)',
  },
  bannerSuccess: {
    borderColor: 'var(--color-success)',
    backgroundColor:
      'var(--color-success-bg, color-mix(in srgb, var(--color-success) 12%, transparent))',
  },
  bannerDanger: {
    borderColor: 'var(--color-danger)',
    backgroundColor:
      'var(--color-danger-bg, color-mix(in srgb, var(--color-danger) 10%, transparent))',
  },
  section: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2-5)',
  },
  sectionTitle: {
    display: 'flex',
    alignItems: 'baseline',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    margin: 0,
    fontSize: 'var(--text-meta)',
    fontWeight: 650,
  },
  eyebrow: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 400,
    letterSpacing: '0.03em',
  },
  modeHeading: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 'var(--space-1)',
  },
  modeHeadingTitle: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-1)',
    margin: 0,
    fontSize: 'var(--text-meta)',
    fontWeight: 650,
  },
  modeHeadingIcon: {
    display: 'inline-flex',
    color: 'var(--color-text-faint)',
  },
  associations: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-1)',
    margin: 0,
    padding: 0,
    listStyle: 'none',
  },
  association: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) minmax(120px, auto)',
      [DRAWER_NARROW]: 'minmax(0, 1fr)',
    },
    minWidth: 0,
    alignItems: 'center',
    gap: 'var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    padding: 'var(--space-2)',
  },
  mapping: {
    display: 'inline-flex',
    minWidth: 0,
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1)',
    color: 'var(--color-text-muted)',
  },
  mappingCode: {
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
    overflowWrap: 'anywhere',
  },
  group: {
    display: 'inline-flex',
    minWidth: 0,
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1)',
    justifyContent: { default: 'flex-end', [DRAWER_NARROW]: 'flex-start' },
  },
  groupLink: {
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'currentcolor',
    color: 'var(--color-action)',
    fontSize: 'var(--text-meta)',
    fontWeight: 560,
    overflowWrap: 'anywhere',
    textDecoration: 'none',
  },
  groupTag: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    whiteSpace: 'nowrap',
  },
  footer: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    width: '100%',
  },
  footerActions: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  skeletonStack: {
    display: 'grid',
    gap: '12px',
    paddingBlock: 'var(--space-3-5)',
  },
})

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
  return (
    <Stack xstyle={styles.body}>
      <HStack xstyle={styles.meta}>
        <ModelPriceStatusBadge
          price={price}
          providerName={detail.catalog_reference?.provider_name}
        />
        {price.updated_at_ms > 0 && (
          <Text as="span" type="inherit" xstyle={styles.faint}>
            {t('models.drawer.updatedAt')} {formatLocalInstant(price.updated_at_ms, intl.locale)}
          </Text>
        )}
      </HStack>

      <HStack xstyle={styles.syncRow}>
        <Button
          variant="secondary"
          size="sm"
          isLoading={syncSnapshot.pending}
          isDisabled={pending || changed}
          icon={<Icon icon={RefreshCw} size="sm" />}
          label={t('models.actions.sync')}
          onClick={() => void priceSync.controller.run()}
        />
        <Text as="span" type="inherit" xstyle={styles.syncScope}>
          {t('models.drawer.syncScope')}
        </Text>
      </HStack>
      {syncSnapshot.succeeded && (
        <HStack xstyle={[styles.banner, styles.bannerSuccess]} role="status">
          {t('models.sync.succeeded')}
        </HStack>
      )}
      {syncSnapshot.failed && (
        <HStack xstyle={[styles.banner, styles.bannerDanger]} role="alert">
          <Text as="span" type="inherit">
            {t('models.sync.failed')}
          </Text>
          <Button
            variant="ghost"
            size="sm"
            isDisabled={pending || changed}
            label={t('common.retry')}
            onClick={() => void priceSync.controller.run()}
          />
        </HStack>
      )}

      <dl {...stylex.props(styles.identity)}>
        <Stack xstyle={styles.identityItem}>
          <dt {...stylex.props(styles.identityTerm)}>{t('models.drawer.pricingChannel')}</dt>
          <dd {...stylex.props(styles.identityValue)}>
            {(price.channel_icon || price.channel_mark) && (
              <Text as="span" type="inherit" xstyle={styles.channelIcon}>
                <ChannelIcon icon={price.channel_icon} mark={price.channel_mark} />
              </Text>
            )}
            <Text as="span" type="inherit" xstyle={styles.channelName}>
              {channelName}
            </Text>
          </dd>
        </Stack>
        <Stack xstyle={styles.identityItem}>
          <dt {...stylex.props(styles.identityTerm)}>{t('models.drawer.upstreamModel')}</dt>
          <dd {...stylex.props(styles.identityValue)}>
            <code {...stylex.props(styles.identityCode)}>{detail.model_id}</code>
          </dd>
        </Stack>
      </dl>

      {price.reference_count > 1 && (
        <Text as="div" type="inherit" display="block" xstyle={styles.warningBanner} role="status">
          {t('models.drawer.sharedImpact', {
            references: price.reference_count,
            clients: detail.client_model_count,
            groups: detail.group_count,
          })}
        </Text>
      )}

      <section {...stylex.props(styles.section)}>
        <Heading level={3} xstyle={styles.sectionTitle}>
          {t('models.drawer.prices')}
          <Text as="span" type="inherit" xstyle={styles.eyebrow}>
            {t('modelPrices.matrix.unit')}
          </Text>
        </Heading>
        {matchedPattern !== null && (
          <Text as="div" type="inherit" display="block" xstyle={styles.warningBanner} role="status">
            {t('modelPrices.rules.patternMatchedBanner', { pattern: matchedPattern })}
          </Text>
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
          <HStack xstyle={styles.modeHeading}>
            <Heading level={3} xstyle={styles.modeHeadingTitle}>
              <Text as="span" type="inherit" xstyle={styles.modeHeadingIcon}>
                <Icon icon={Zap} size="xsm" />
              </Text>
              {t('models.drawer.fastPrices')}
            </Heading>
            <Text as="span" type="inherit" xstyle={styles.eyebrow}>
              {t('modelPrices.matrix.unit')}
            </Text>
          </HStack>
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
      </section>

      <section {...stylex.props(styles.section)}>
        <Heading level={3} xstyle={styles.sectionTitle}>
          {t('models.drawer.relationships')}
        </Heading>
        <Text as="p" display="block" xstyle={styles.faint}>
          {t('models.drawer.relationshipsHelp', { count: price.reference_count })}
        </Text>
        <VStack as="ul" xstyle={styles.associations}>
          {detail.associations.map((association) => (
            <VStack
              as="li"
              key={`${association.client_model}:${association.group.id}`}
              xstyle={styles.association}
            >
              <Text
                as="span"
                type="inherit"
                xstyle={styles.mapping}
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
                <code {...stylex.props(styles.mappingCode)}>{association.client_model}</code>
                {association.alias_applied && (
                  <>
                    <Text as="span" type="inherit" aria-hidden>
                      →
                    </Text>
                    <code {...stylex.props(styles.mappingCode)}>{detail.model_id}</code>
                  </>
                )}
              </Text>
              <Text as="span" type="inherit" xstyle={styles.group}>
                <Text as="span" type="inherit" xstyle={styles.eyebrow}>
                  {t('models.drawer.group')}
                </Text>
                <RouteLink
                  to={`${pagePath('groups')}/${association.group.id}?tab=models`}
                  {...stylex.props(styles.groupLink)}
                >
                  {association.group.name}
                </RouteLink>
                {!association.group.enabled && (
                  <Text as="span" type="inherit" xstyle={styles.groupTag}>
                    {t('models.detail.groupDisabled')}
                  </Text>
                )}
              </Text>
            </VStack>
          ))}
        </VStack>
      </section>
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
      <HStack xstyle={styles.footer}>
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
        <Text as="span" type="inherit" xstyle={styles.footerActions}>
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
        </Text>
      </HStack>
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
        <Stack xstyle={styles.skeletonStack} role="status" aria-label={t('models.drawer.loading')}>
          <Skeleton height={28} radius={2} />
          <Skeleton height={64} radius={2} />
          <Skeleton height={120} radius={2} />
          <Skeleton height={160} radius={2} />
          <Skeleton height={140} radius={2} />
        </Stack>
      ) : detailQuery.isError ? (
        <Stack xstyle={styles.body}>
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
