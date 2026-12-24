import { Button, Selector, Switch, Tooltip, Icon, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { Trash2 } from 'lucide-react'
import type { ComponentProps, Ref } from 'react'
import type { ProtocolValue } from '@shared/control/protocols'
import type { ModelDraftItem } from '@shared/domain/groups/models/model-diff'
import { reasoningEffortValues } from '@shared/control/resources/model-route-schedule'
import { pagePath } from '@shared/routing/page-routes'
import { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'
import { stringifySharedRouteSearch } from '../../../app/search-codec'
import { ModelAliasEditor, type ModelAliasEditorHandle } from '../../models/ModelAliasEditor'
import { styles } from './group-models-tab.styles'

type EditorProps = ComponentProps<typeof ModelAliasEditor<ModelDraftItem>>
type RowTarget = (item: ModelDraftItem) => object | null

export function GroupModelTable({
  modelEditorRef,
  draft,
  conflicts,
  aliasEditorLabels,
  createManualRow,
  operationBlocked,
  updateModels,
  scheduleChannelId,
  groupId,
  savedModelIDByKey,
  scheduleHrefFor,
  nativeProbeProtocols,
  probeProtocolOptions,
  probeProtocol,
  setProbeProtocol,
  probePending,
  probeRowTarget,
  probeRow,
  supportsModelFingerprint,
  fingerprintRowTarget,
  fingerprintRunning,
  fingerprintRow,
}: {
  modelEditorRef: Ref<ModelAliasEditorHandle>
  draft: ModelDraftItem[]
  conflicts: EditorProps['conflicts']
  aliasEditorLabels: EditorProps['labels']
  createManualRow: EditorProps['createRow']
  operationBlocked: boolean
  updateModels: EditorProps['onChange']
  scheduleChannelId: string
  groupId: number
  savedModelIDByKey: Map<number, string>
  scheduleHrefFor: (item: ModelDraftItem) => string
  nativeProbeProtocols: ReadonlySet<ProtocolValue>
  probeProtocolOptions: { value: string; label: string }[]
  probeProtocol: ProtocolValue | ''
  setProbeProtocol: (value: ProtocolValue | '') => void
  probePending: boolean
  probeRowTarget: RowTarget
  probeRow: (item: ModelDraftItem) => void
  supportsModelFingerprint: boolean
  fingerprintRowTarget: RowTarget
  fingerprintRunning: boolean
  fingerprintRow: (item: ModelDraftItem) => void
}) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block">
      <ModelAliasEditor<ModelDraftItem>
        ref={modelEditorRef}
        value={draft}
        conflicts={conflicts}
        labels={aliasEditorLabels}
        createRow={createManualRow}
        disabled={operationBlocked}
        searchable={false}
        addable={false}
        hideEmptyHeader
        hideActionsHeader
        thirdColumnLabel={t('group.modelEditor.schedulingPricing')}
        onChange={updateModels}
        removeColumnLabel={t('group.modelEditor.removeColumn')}
        removeIcon={<Icon icon={Trash2} size="sm" />}
        extraColumn={{
          label: t('group.modelEditor.testAlias'),
          render: (item) => (
            <Text as="div" type="inherit" display="block" xstyle={styles.testAlias} data-testid="group-models__test-alias">
              {item.test_alias ? (
                <code {...stylex.props(styles.testAliasCode)}>{item.test_alias}</code>
              ) : (
                <Text as="span" type="inherit" xstyle={styles.testAliasPending}>
                  {t('group.modelEditor.testAliasPending')}
                </Text>
              )}
            </Text>
          ),
        }}
        splitRoutingColumns
        renderReasoningColumn={(item) => (
          <Text as="div" type="inherit" display="block" xstyle={styles.reasoningCell}>
            <Selector
              size="sm"
              variant="input"
              width="100%"
              label={t('group.modelEditor.reasoningFor', {
                id: item.alias.trim() ? `${item.id} (${item.alias})` : item.id,
              })}
              isLabelHidden
              options={[
                { value: '', label: t('group.modelEditor.reasoningInherit') },
                ...reasoningEffortValues
                  .filter(
                    (value) =>
                      value !== 'none' ||
                      (scheduleChannelId !== 'gemini' && scheduleChannelId !== 'google_vertex') ||
                      item.reasoning_effort === 'none',
                  )
                  .map((value) => ({
                    value,
                    label: value,
                    disabled:
                      value === 'none' &&
                      (scheduleChannelId === 'gemini' || scheduleChannelId === 'google_vertex'),
                  })),
              ]}
              value={item.reasoning_effort ?? ''}
              isDisabled={operationBlocked}
              onChange={(value) =>
                updateModels(
                  draft.map((row) =>
                    row.key === item.key ? { ...row, reasoning_effort: value } : row,
                  ),
                )
              }
            />
            <Text as="div" type="inherit" display="block" xstyle={styles.scheduleControl}>
              <Switch
                id={`group-model-enabled-${groupId}-${item.key}`}
                size="sm"
                isLabelHidden
                value={item.enabled ?? true}
                isDisabled={operationBlocked}
                label={t('group.modelEditor.enabledFor', {
                  id: item.alias.trim() ? `${item.id} (${item.alias})` : item.id,
                })}
                onChange={(checked) =>
                  updateModels(
                    draft.map((row) => (row.key === item.key ? { ...row, enabled: checked } : row)),
                  )
                }
              />
            </Text>
          </Text>
        )}
        renderThirdColumn={(item) => (
          <Text as="div" type="inherit" display="block" xstyle={styles.pricingCell}>
            {item.pricing_status === 'pending' &&
            item.price_id !== undefined &&
            savedModelIDByKey.get(item.key) === item.id.trim() ? (
              <RouteLink
                to={`${pagePath('schedule')}${stringifySharedRouteSearch({ selected_price_id: item.price_id })}`}
                {...stylex.props(styles.pricingLink)}
              >
                <Text as="span" type="inherit" xstyle={[styles.priceStatus, styles.priceStatusPending]}>
                  {t('group.modelEditor.pricingStatus.pending')}
                </Text>
              </RouteLink>
            ) : (
              <Text as="span" type="inherit"
                xstyle={[styles.priceStatus,
                  item.pricing_status === 'configured'
                    ? styles.priceStatusConfigured
                    : styles.priceStatusPending]}
              >
                {t(`group.modelEditor.pricingStatus.${item.pricing_status}`)}
              </Text>
            )}
            {item.circuit_breaker && (
              <Text as="span" type="inherit" xstyle={styles.breakerSummary}>
                {t('group.modelEditor.breaker')}: {item.circuit_breaker.blacklist_threshold ?? '—'}
              </Text>
            )}
          </Text>
        )}
        renderRowActions={(item) => (
          <Text as="div" type="inherit" display="block" xstyle={styles.pricingCell}>
            <RouteLink
              to={scheduleHrefFor(item)}
              {...stylex.props(styles.scheduleLink)}
              data-testid="group-models__schedule-link"
            >
              {t('group.modelEditor.schedule')}
            </RouteLink>
            {nativeProbeProtocols.size > 0 && (
              <Selector
                size="sm"
                variant="input"
                label={t('monitor.modelProbe.protocolLabel')}
                options={probeProtocolOptions}
                value={probeProtocol}
                onChange={(value) => setProbeProtocol(value as ProtocolValue | '')}
                isDisabled={probePending}
              />
            )}
            <Tooltip
              content={probeRowTarget(item) === null ? t('monitor.modelProbe.draftHint') : ''}
            >
              <Button
                variant="ghost"
                size="sm"
                xstyle={styles.rowActionButton}
                isDisabled={probeRowTarget(item) === null || probePending}
                onClick={() => probeRow(item)}
                label={t('monitor.modelProbe.button')}
              />
            </Tooltip>
            {supportsModelFingerprint && (
              <Tooltip
                content={
                  fingerprintRowTarget(item) === null ? t('monitor.modelFingerprint.draftHint') : ''
                }
              >
                <Button
                  variant="ghost"
                  size="sm"
                  xstyle={styles.rowActionButton}
                  isDisabled={fingerprintRowTarget(item) === null || fingerprintRunning}
                  onClick={() => fingerprintRow(item)}
                  label={t('monitor.modelFingerprint.button')}
                />
              </Tooltip>
            )}
          </Text>
        )}
      />
    </Text>
  )
}
