import { Button, EmptyState, Icon, Skeleton, Stack } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { TriangleAlert } from 'lucide-react'
import { useImperativeHandle, type Ref } from 'react'
import { useIntl } from 'react-intl'

import { controlQueryKeys } from '@shared/control/query-keys'
import {
  getUpstreamModelDetail,
  type UpstreamModelDetailDto,
} from '@shared/control/resources/models'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { useStableLoading } from '../../app/collection-loading'
import { CopyButton } from '../../components/CopyButton'
import { DetailPanel } from '../../components/DetailPanel'
import { ModelPriceResetDialog } from './ModelPriceResetDialog'
import { useModelPriceEditor } from './use-model-price-editor'
import { useModelPriceSync } from './use-model-price-sync'
import { UpstreamDrawerBody } from './model-upstream-drawer-parts'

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
        <Stack
          direction="vertical"
          gap={3}
          paddingBlock={3}
          role="status"
          aria-label={t('models.drawer.loading')}
        >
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
