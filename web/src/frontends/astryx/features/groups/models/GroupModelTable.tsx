import { Button, Selector, Switch, Tooltip } from '@astryxdesign/core'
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
  scheduleHrefFor(item: ModelDraftItem): string
  nativeProbeProtocols: ReadonlySet<ProtocolValue>
  probeProtocolOptions: { value: string; label: string }[]
  probeProtocol: ProtocolValue | ''
  setProbeProtocol(value: ProtocolValue | ''): void
  probePending: boolean
  probeRowTarget: RowTarget
  probeRow(item: ModelDraftItem): void
  supportsModelFingerprint: boolean
  fingerprintRowTarget: RowTarget
  fingerprintRunning: boolean
  fingerprintRow(item: ModelDraftItem): void
}) {
  const t = useT()
  return (
    <div className="group-model-rows">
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
        removeIcon={<Trash2 size={16} aria-hidden="true" />}
        extraColumn={{
          label: t('group.modelEditor.testAlias'),
          render: (item) => (
            <div {...stylex.props(styles.testAlias)} data-testid="group-models__test-alias">
              {item.test_alias ? (
                <code {...stylex.props(styles.testAliasCode)}>{item.test_alias}</code>
              ) : (
                <span className="group-model-test-alias-pending">
                  {t('group.modelEditor.testAliasPending')}
                </span>
              )}
            </div>
          ),
        }}
        splitRoutingColumns
        renderReasoningColumn={(item) => (
          <div {...stylex.props(styles.pricingCell)}>
            <label {...stylex.props(styles.scheduleControl)}>
              <select
                aria-label={t('group.modelEditor.reasoningFor', {
                  id: item.alias.trim() ? `${item.id} (${item.alias})` : item.id,
                })}
                value={item.reasoning_effort ?? ''}
                disabled={operationBlocked}
                {...stylex.props(styles.scheduleSelect)}
                onChange={(event) =>
                  updateModels(
                    draft.map((row) =>
                      row.key === item.key ? { ...row, reasoning_effort: event.target.value } : row,
                    ),
                  )
                }
              >
                <option value="">{t('group.modelEditor.reasoningInherit')}</option>
                {reasoningEffortValues
                  .filter(
                    (value) =>
                      value !== 'none' ||
                      (scheduleChannelId !== 'gemini' && scheduleChannelId !== 'google_vertex') ||
                      item.reasoning_effort === 'none',
                  )
                  .map((value) => (
                    <option
                      key={value}
                      value={value}
                      disabled={
                        value === 'none' &&
                        (scheduleChannelId === 'gemini' || scheduleChannelId === 'google_vertex')
                      }
                    >
                      {value}
                    </option>
                  ))}
              </select>
            </label>
            <div {...stylex.props(styles.scheduleControl)}>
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
            </div>
          </div>
        )}
        renderThirdColumn={(item) => (
          <div {...stylex.props(styles.pricingCell)}>
            {item.pricing_status === 'pending' &&
            item.price_id !== undefined &&
            savedModelIDByKey.get(item.key) === item.id.trim() ? (
              <RouteLink
                to={`${pagePath('schedule')}${stringifySharedRouteSearch({ selected_price_id: item.price_id })}`}
                {...stylex.props(styles.pricingLink)}
              >
                <span className="group-model-price-status group-model-price-status--pending">
                  {t('group.modelEditor.pricingStatus.pending')}
                </span>
              </RouteLink>
            ) : (
              <span
                className={`group-model-price-status group-model-price-status--${item.pricing_status}`}
              >
                {t(`group.modelEditor.pricingStatus.${item.pricing_status}`)}
              </span>
            )}
            {item.circuit_breaker && (
              <span {...stylex.props(styles.breakerSummary)}>
                {t('group.modelEditor.breaker')}: {item.circuit_breaker.blacklist_threshold ?? '—'}
              </span>
            )}
          </div>
        )}
        renderRowActions={(item) => (
          <div {...stylex.props(styles.pricingCell)}>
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
            <span className="group-model-row-action">
              <Tooltip
                content={probeRowTarget(item) === null ? t('monitor.modelProbe.draftHint') : ''}
              >
                <Button
                  variant="ghost"
                  size="sm"
                  isDisabled={probeRowTarget(item) === null || probePending}
                  onClick={() => probeRow(item)}
                  label={t('monitor.modelProbe.button')}
                />
              </Tooltip>
            </span>
            {supportsModelFingerprint && (
              <span className="group-model-row-action">
                <Tooltip
                  content={
                    fingerprintRowTarget(item) === null
                      ? t('monitor.modelFingerprint.draftHint')
                      : ''
                  }
                >
                  <Button
                    variant="ghost"
                    size="sm"
                    isDisabled={fingerprintRowTarget(item) === null || fingerprintRunning}
                    onClick={() => fingerprintRow(item)}
                    label={t('monitor.modelFingerprint.button')}
                  />
                </Tooltip>
              </span>
            )}
          </div>
        )}
      />
    </div>
  )
}
