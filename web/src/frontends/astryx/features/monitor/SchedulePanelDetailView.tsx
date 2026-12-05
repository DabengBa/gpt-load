import * as stylex from '@stylexjs/stylex'
import { AlertDialog, Button, Popover, Selector } from '@astryxdesign/core'
import { Ellipsis, TriangleAlert } from 'lucide-react'
import { Fragment, type JSX, type ReactNode } from 'react'

import type { ModelRouteScheduleDetailDto, ModelRouteScheduleEntryDto, ModelRouteScheduleGroupDto } from '@shared/control/resources/model-route-schedule'


import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { StickySaveBar } from '../../components/StickySaveBar'
import { ModelProbeScopeDialog } from '../models/ModelProbeScopeDialog'
import { ScheduleFeedback } from './ScheduleFeedback'
import { ScheduleNumberInput } from './ScheduleNumberInput'
import { FIELD_BOUNDS, ROW_NUMBER_FIELDS, fieldKey, groupDetailHref, rowKey } from './schedule-detail-model'
import { contextKey } from './schedule-write-target'
import { ScheduleTableHeader } from './ScheduleTableHeader'
import { styles } from './parts/schedulePanelDetailStyles'
import type { SchedulePanelDetailLabels } from './schedule-panel-detail-types'

export interface SchedulePanelDetailViewProps {
  t: ReturnType<typeof useT>
  text: (key: keyof SchedulePanelDetailLabels) => string
  contextControl: ReactNode
  detail: ModelRouteScheduleDetailDto | undefined
  loading: boolean
  error: string
  stale: boolean
  labels: Partial<SchedulePanelDetailLabels>
  selectedRow: string | undefined
  draftMap: Record<string, import('./schedule-detail-model').Draft>
  invalidInputs: Record<string, boolean>
  saveStatus: 'idle' | 'saved' | 'error'
  saveError: string
  pending: boolean
  recovering: string
  writeBlocks: ReadonlyMap<string, { kind: 'unknown' | 'refresh'; revision?: number }>

  probeScopes: { all: import('@shared/control/resources/model-probe').ModelProbeTargetDto[]; enabled: import('@shared/control/resources/model-probe').ModelProbeTargetDto[] }
  probeScopeOpen: boolean
  pendingProbe: { groupId: number; modelId: string } | null
  menuRow: string | null
  observedLabel: string
  rows: { group: ModelRouteScheduleGroupDto; entry: ModelRouteScheduleEntryDto }[]
  scheduleTableRef: React.Ref<HTMLDivElement>
  dirty: boolean
  invalid: boolean
  setProbeScopeOpen: (open: boolean) => void
  setMenuRow: (row: string | null) => void
  onRefresh: () => void
  onRowChange: (row: string | undefined) => void
  discard: () => void
  save: () => void
  entryEnabled: (groupID: number, entry: ModelRouteScheduleEntryDto) => boolean
  shareValue: (groupID: number, entry: ModelRouteScheduleEntryDto) => number
  formatCount: (value: number) => string
  formatRate: (value: number) => string
  inputValue: (groupID: number, entry: ModelRouteScheduleEntryDto, field: import('./schedule-detail-model').EditableField) => string
  setInput: (groupID: number, entry: ModelRouteScheduleEntryDto, field: import('./schedule-detail-model').EditableField, value: string) => void
  entryReasoningValue: (groupID: number, entry: ModelRouteScheduleEntryDto) => string
  reasoningOptionsFor: (group: ModelRouteScheduleGroupDto, entry: ModelRouteScheduleEntryDto) => { value: string; label: string }[]
  setEntryReasoning: (groupID: number, entry: ModelRouteScheduleEntryDto, value: string) => void
  breakerRecoveryLabel: (entry: ModelRouteScheduleEntryDto) => string
  toggleEntryEnabled: (groupID: number, entry: ModelRouteScheduleEntryDto, next: boolean) => void
  recover: (groupID: number, entry: ModelRouteScheduleEntryDto) => void
  requestProbe: (groupId: number, modelId: string, disabled: boolean) => void
  confirmSingleProbe: () => void
  handleSingleProbeOpen: (open: boolean) => void
  probeVisibleRows: () => void
  confirmProbeAll: () => void
  confirmProbeEnabled: () => void
  onOpenPrice: ((groupId: number, modelId: string) => void) | undefined
}

export function SchedulePanelDetailView({
  t, text, contextControl, detail, loading, error, stale, labels, selectedRow,
  draftMap, invalidInputs, saveStatus, saveError, pending, recovering, writeBlocks,
  probeScopes, probeScopeOpen, pendingProbe, menuRow,
  observedLabel, rows, scheduleTableRef, dirty, invalid, setProbeScopeOpen, setMenuRow, onRefresh,
  onRowChange, discard, save, entryEnabled, shareValue, formatCount, formatRate, inputValue,
  setInput, entryReasoningValue, reasoningOptionsFor, setEntryReasoning, breakerRecoveryLabel,
  toggleEntryEnabled, recover, requestProbe, confirmSingleProbe, handleSingleProbeOpen,
  probeVisibleRows, confirmProbeAll, confirmProbeEnabled, onOpenPrice,
}: SchedulePanelDetailViewProps): JSX.Element {

  return (
    <section {...stylex.props(styles.detail)} aria-labelledby="schedule-detail-title">
      <h2 id="schedule-detail-title" {...stylex.props(styles.srOnly)}>
        {text('title')}
      </h2>
      <header {...stylex.props(styles.header)}>
        {contextControl}
        <div {...stylex.props(styles.headerActions)}>
          {observedLabel !== '' && <span {...stylex.props(styles.observed)}>{observedLabel}</span>}
          {error === '' && (
            <Button
              label={text('refresh')}
              variant="secondary"
              size="sm"
              xstyle={styles.rowAction}
              isDisabled={pending || loading}
              onClick={onRefresh}
            />
          )}
          {rows.length > 0 && (
            <Button
              variant="secondary"
              size="sm"
              xstyle={styles.rowAction}
              isDisabled={pending}
              tooltip={t('monitor.modelProbe.description')}
              label={t('monitor.modelProbe.batch', { count: probeScopes.all.length })}
              onClick={probeVisibleRows}
            />
          )}
        </div>
      </header>

      {loading ? (
        <ScheduleFeedback state="loading" message={text('loading')} />
      ) : error !== '' ? (
        <ScheduleFeedback
          state="error"
          message={error}
          retryLabel={text('refresh')}
          onRetry={onRefresh}
        />
      ) : detail !== undefined ? (
        <>
          {stale && (
            <ScheduleFeedback
              state="stale"
              message={text('stale')}
              retryLabel={text('refresh')}
              onRetry={onRefresh}
            />
          )}
          {(detail.external_model === null || !detail.routable) && (
            <ScheduleFeedback
              state="stale"
              message={text('routeUnavailable')}
              retryLabel={text('refresh')}
              onRetry={onRefresh}
            />
          )}
          {(saveError !== '' || writeBlocks.get(contextKey(detail))?.kind === 'unknown') && (
            <div
              {...stylex.props(styles.inlineDanger)}
              role="alert"
              aria-live="assertive"
              aria-atomic="true"
            >
              <span {...stylex.props(styles.inlineGlyph)} aria-hidden="true">
                <TriangleAlert size={16} aria-hidden />
              </span>
              <span {...stylex.props(styles.inlineMessage)}>
                {writeBlocks.get(contextKey(detail))?.kind === 'unknown'
                  ? t('monitor.schedule.detail.writeResultUnknown')
                  : saveError}
              </span>
              {writeBlocks.get(contextKey(detail))?.kind !== 'unknown' && (
                <span {...stylex.props(styles.inlineAction)}>
                  <button type="button" {...stylex.props(styles.linkButton)} onClick={onRefresh}>
                    {text('refreshToResolve')}
                  </button>
                </span>
              )}
            </div>
          )}

          {rows.length === 0 ? (
            <div {...stylex.props(styles.empty)} role="status">
              {text('noEntries')}
            </div>
          ) : (
            <div ref={scheduleTableRef} {...stylex.props(styles.tableWrap)}>
              <div
                role="table"
                aria-label={text('title')}
                data-schedule-candidates
                {...stylex.props(styles.table)}
              >
                <ScheduleTableHeader text={text} t={t} />
                {rows.map(({ group, entry }, index) => {
                  const key = rowKey(group.group_id, entry.entry_id)
                  const derived = entry.entry_id.startsWith('derived:')
                  const enabled = entryEnabled(group.group_id, entry)
                  const needsRecovery = entry.runtime.state !== 'available'
                  const rowChanged = Object.keys(draftMap[key] ?? {}).length > 0
                  const rowLabel = `${entry.model_id} · ${group.group_name}`
                  const reason = !group.enabled
                    ? 'group_disabled'
                    : !enabled
                      ? 'entry_disabled'
                      : entry.reason_code
                  const eligibility =
                    reason === 'entry_disabled' && enabled
                      ? text('unknownReason')
                      : reason !== null
                        ? (labels.reasonLabels?.[reason] ?? text('unknownReason'))
                        : entry.routable
                          ? t('monitor.schedule.detail.schedulable')
                          : text('unknownReason')
                  const toggleLabel = `${t(enabled ? 'monitor.schedule.detail.disableEntry' : 'monitor.schedule.detail.enableEntry')} ${rowLabel}`
                  const displayedShare = (shareValue(group.group_id, entry) * 100).toFixed(1)
                  return (
                    <Fragment key={key}>
                      {(index === 0 || rows[index - 1]?.entry.priority !== entry.priority) && (
                        <div
                          role="row"
                          data-priority-group={entry.priority}
                          style={{
                            backgroundColor:
                              'color-mix(in srgb, var(--color-surface-sunken) 55%, var(--color-surface))',
                          }}
                          {...stylex.props(styles.priorityGroup)}
                        >
                          <span role="rowheader" aria-colspan={6}>
                            {text('priority')} {entry.priority}
                          </span>
                          <span aria-hidden="true" {...stylex.props(styles.priorityRule)} />
                        </div>
                      )}
                      <div
                        data-row-key={key}
                        role="row"
                        tabIndex={0}
                        aria-selected={selectedRow === key}
                        style={{
                          backgroundColor:
                            selectedRow === key
                              ? 'var(--color-action-soft)'
                              : rowChanged
                                ? 'color-mix(in srgb, var(--color-action-soft) 35%, var(--color-surface))'
                                : undefined,
                        }}
                        onClick={() => onRowChange(key)}
                        onKeyDown={(event) => {
                          if (
                            event.target === event.currentTarget &&
                            (event.key === 'Enter' || event.key === ' ')
                          ) {
                            event.preventDefault()
                            onRowChange(key)
                          }
                        }}
                        {...stylex.props(styles.row)}
                      >
                        <div role="cell" {...stylex.props(styles.cell, styles.identity)}>
                          <strong
                            {...stylex.props(
                              styles.cellStrong,
                              (!group.enabled || !enabled) && styles.disabledContent,
                            )}
                          >
                            {entry.model_id}
                          </strong>
                          <RouteLink
                            to={groupDetailHref(group.group_id)}
                            {...stylex.props(styles.groupLink)}
                            onClick={(event) => event.stopPropagation()}
                          >
                            {group.group_name}
                          </RouteLink>
                          {entry.alias !== '' &&
                            entry.alias !== detail.external_model &&
                            entry.alias !== entry.model_id && (
                              <span {...stylex.props(styles.cellSmall)}>{entry.alias}</span>
                            )}
                          {derived && (
                            <span {...stylex.props(styles.cellSmall)}>
                              {text('derivedReadOnly')}
                            </span>
                          )}
                        </div>
                        <div role="cell" {...stylex.props(styles.cell, styles.statusCell)}>
                          {eligibility !== null && (
                            <span
                              {...stylex.props(
                                styles.eligibility,
                                reason === 'group_disabled' ||
                                  (reason === 'entry_disabled' && !enabled)
                                  ? styles.statusDisabled
                                  : (reason === null || reason === 'tier_demoted') && entry.routable
                                    ? styles.statusAvailable
                                    : styles.statusWarningBadge,
                              )}
                            >
                              {eligibility}
                            </span>
                          )}
                          {entry.runtime.state !== 'available' && (
                            <span {...stylex.props(styles.cellSmall, styles.statusAttention)}>
                              {t('monitor.schedule.detail.entryHealth')}:{' '}
                              {entry.runtime.state === 'cooldown'
                                ? text('cooldown')
                                : text('blacklisted')}
                            </span>
                          )}
                          {eligibility === null &&
                            entry.runtime.state === 'available' &&
                            entry.runtime.failure_count === 0 &&
                            '—'}
                          {entry.runtime.failure_count > 0 && (
                            <span {...stylex.props(styles.cellSmall)}>
                              {entry.runtime.failure_count} {text('failures')}
                            </span>
                          )}
                        </div>
                        <div role="cell" {...stylex.props(styles.cell, styles.metrics)}>
                          <span {...stylex.props(styles.metricValue)}>
                            <span {...stylex.props(styles.metricLabel)}>{text('calls24h')}</span>
                            {formatCount(group.request_count)}
                          </span>
                          <span {...stylex.props(styles.metricValue, styles.metricRate)}>
                            <span {...stylex.props(styles.metricLabel)}>
                              {text('successRate24h')}
                            </span>
                            {group.request_count === 0 ? '—' : formatRate(group.success_rate)}
                          </span>
                        </div>
                        <div
                          role="cell"
                          data-schedule-settings
                          {...stylex.props(styles.cell, styles.settings)}
                          onClick={(event) => event.stopPropagation()}
                        >
                          {/* Priority then weight: one definition so the visible
                            bounds and the accessible names cannot drift apart. */}
                          {ROW_NUMBER_FIELDS.map((field) => (
                            <div key={field} {...stylex.props(styles.controlGroup)}>
                              <span aria-hidden {...stylex.props(styles.controlLabel)}>
                                {text(field)}
                              </span>
                              <ScheduleNumberInput
                                id={`${field}-${index}`}
                                compact
                                label={`${text(field)} ${rowLabel}`}
                                value={inputValue(group.group_id, entry, field)}
                                min={FIELD_BOUNDS[field].min}
                                max={FIELD_BOUNDS[field].max}
                                invalid={
                                  invalidInputs[fieldKey(group.group_id, entry.entry_id, field)] ===
                                  true
                                }
                                invalidMessage={text('invalidValue')}
                                disabled={pending || derived}
                                onChange={(value) => setInput(group.group_id, entry, field, value)}
                              />
                            </div>
                          ))}
                          <div {...stylex.props(styles.controlGroup)}>
                            <span aria-hidden {...stylex.props(styles.controlLabel)}>
                              {text('reasoning')}
                            </span>
                            <Selector
                              label={`${text('reasoning')} ${rowLabel}`}
                              isLabelHidden
                              size="sm"
                              width="100%"
                              controlXstyle={styles.selector}
                              value={entryReasoningValue(group.group_id, entry)}
                              options={reasoningOptionsFor(group, entry)}
                              isDisabled={pending || derived}
                              onChange={(value) => setEntryReasoning(group.group_id, entry, value)}
                            />
                          </div>
                        </div>
                        <div
                          role="cell"
                          {...stylex.props(
                            styles.cell,
                            styles.cellShare,
                            (!group.enabled || !enabled) && styles.disabledContent,
                          )}
                        >
                          <span {...stylex.props(styles.shareLabel)}>{text('share')} </span>
                          {`${displayedShare}%`}
                          <div
                            data-share-track
                            aria-hidden="true"
                            {...stylex.props(styles.shareTrack)}
                          >
                            <div
                              data-share-fill
                              {...stylex.props(styles.shareFill)}
                              style={{
                                width: `${Math.min(100, Math.max(0, Number(displayedShare)))}%`,
                              }}
                            />
                          </div>
                        </div>
                        <div
                          role="cell"
                          {...stylex.props(styles.cell, styles.actions)}
                          onClick={(event) => event.stopPropagation()}
                        >
                          <button
                            type="button"
                            role="switch"
                            aria-checked={enabled}
                            aria-label={toggleLabel}
                            title={toggleLabel}
                            disabled={
                              pending ||
                              (detail !== undefined && writeBlocks.has(contextKey(detail))) ||
                              derived
                            }
                            {...stylex.props(styles.toggle)}
                            onClick={() => {
                              void toggleEntryEnabled(group.group_id, entry, !enabled)
                            }}
                          >
                            <span
                              {...stylex.props(styles.toggleTrack, enabled && styles.toggleTrackOn)}
                            >
                              <span
                                {...stylex.props(
                                  styles.toggleThumb,
                                  enabled && styles.toggleThumbOn,
                                )}
                              />
                            </span>
                          </button>
                          {needsRecovery ? (
                            <Button
                              label={text('recover')}
                              isLoading={recovering === key}
                              variant="secondary"
                              size="sm"
                              xstyle={styles.rowAction}
                              isDisabled={pending || derived}
                              onClick={() => {
                                void recover(group.group_id, entry)
                              }}
                            />
                          ) : (
                            <Button
                              label={t('monitor.modelProbe.button')}
                              variant="ghost"
                              size="sm"
                              xstyle={[styles.rowAction, styles.probeAction]}
                              isDisabled={pending || derived}
                              onClick={() =>
                                requestProbe(group.group_id, entry.model_id, !group.enabled)
                              }
                            />
                          )}
                          <Popover
                            isOpen={menuRow === key}
                            onOpenChange={(open) => setMenuRow(open ? key : null)}
                            placement="below"
                            alignment="end"
                            width={300}
                            label={t('monitor.schedule.detail.moreActions', {
                              model: entry.model_id,
                              group: group.group_name,
                            })}
                            closeButtonLabel={t('common.close')}
                            content={
                              <div
                                {...stylex.props(styles.menu)}
                                onClick={(event) => event.stopPropagation()}
                              >
                                <div {...stylex.props(styles.menuActions)}>
                                  <Button
                                    label={t('modelPrices.matrix.heading')}
                                    variant="secondary"
                                    size="sm"
                                    isDisabled={pending || onOpenPrice === undefined}
                                    onClick={() => {
                                      setMenuRow(null)
                                      onOpenPrice?.(group.group_id, entry.model_id)
                                    }}
                                  />
                                  {needsRecovery && (
                                    <Button
                                      label={t('monitor.modelProbe.button')}
                                      variant="secondary"
                                      size="sm"
                                      isDisabled={pending || derived}
                                      onClick={() => {
                                        setMenuRow(null)
                                        requestProbe(group.group_id, entry.model_id, !group.enabled)
                                      }}
                                    />
                                  )}
                                </div>
                                <div {...stylex.props(styles.menuField)}>
                                  <span>{t('monitor.schedule.detail.concurrencyLimit')}</span>
                                  <ScheduleNumberInput
                                    id={`concurrency-${index}`}
                                    label={`${t('monitor.schedule.detail.concurrencyLimit')} ${rowLabel}`}
                                    value={inputValue(group.group_id, entry, 'concurrency_limit')}
                                    placeholder={String(entry.concurrency_limit ?? 0)}
                                    min={FIELD_BOUNDS.concurrency_limit.min}
                                    max={FIELD_BOUNDS.concurrency_limit.max}
                                    invalid={
                                      invalidInputs[
                                        fieldKey(
                                          group.group_id,
                                          entry.entry_id,
                                          'concurrency_limit',
                                        )
                                      ] === true || draftMap[key]?.concurrency_limit === null
                                    }
                                    invalidMessage={t(
                                      'monitor.schedule.detail.invalidConcurrencyLimit',
                                    )}
                                    disabled={pending || derived}
                                    onChange={(value) =>
                                      setInput(group.group_id, entry, 'concurrency_limit', value)
                                    }
                                  />
                                  <span {...stylex.props(styles.menuHelp)}>
                                    {t('monitor.schedule.detail.concurrencyHelp')}
                                  </span>
                                </div>
                                <div {...stylex.props(styles.breaker)}>
                                  <strong>{text('breakerRecovery')}</strong>
                                  <span {...stylex.props(styles.cellSmall)}>
                                    {breakerRecoveryLabel(entry)}
                                  </span>
                                </div>
                              </div>
                            }
                          >
                            <Button
                              label={`${t('monitor.schedule.detail.more')} ${rowLabel}`}
                              icon={<Ellipsis size={16} aria-hidden="true" />}
                              isIconOnly
                              variant="ghost"
                              size="sm"
                              xstyle={styles.rowAction}
                              isDisabled={pending}
                            />
                          </Popover>
                        </div>
                      </div>
                    </Fragment>
                  )
                })}
              </div>
            </div>
          )}

          <StickySaveBar
            appearance="ledger"
            dirty={dirty}
            pending={pending}
            status={saveStatus}
            error={saveStatus === 'error' ? saveError : ''}
            errorActionLabel={
              saveStatus === 'error' && writeBlocks.get(contextKey(detail))?.kind !== 'unknown'
                ? text('refreshToResolve')
                : ''
            }
            onErrorAction={onRefresh}
            statusContent={
              saveStatus === 'saved' ? (
                <span>{text('saved')}</span>
              ) : dirty ? (
                <span>
                  {Object.keys(draftMap).length > 0 &&
                    t('monitor.schedule.detail.dirtySummary', {
                      entries: Object.keys(draftMap).length,
                      fields: Object.values(draftMap).reduce(
                        (total, draft) => total + Object.keys(draft).length,
                        0,
                      ),
                    })}
                  {invalid &&
                    `${Object.keys(draftMap).length > 0 ? ' · ' : ''}${t('monitor.schedule.detail.invalidInputs', { count: Math.max(1, Object.values(invalidInputs).filter(Boolean).length) })}`}
                </span>
              ) : null
            }
            actions={
              <>
                <Button
                  variant="ghost"
                  size="sm"
                  isDisabled={pending}
                  label={text('discard')}
                  onClick={discard}
                />
                <Button
                  variant="primary"
                  size="sm"
                  isDisabled={pending || invalid}
                  label={text('save')}
                  onClick={() => void save()}
                />
              </>
            }
          />
        </>
      ) : null}

      <ModelProbeScopeDialog
        open={probeScopeOpen}
        total={probeScopes.all.length}
        disabledCount={probeScopes.all.length - probeScopes.enabled.length}
        onOpenChange={setProbeScopeOpen}
        onProbeAll={confirmProbeAll}
        onProbeEnabled={confirmProbeEnabled}
      />
      <AlertDialog
        isOpen={pendingProbe !== null}
        title={t('monitor.modelProbe.disabledConfirm.title')}
        description={t('monitor.modelProbe.disabledConfirm.description')}
        cancelLabel={t('monitor.modelProbe.disabledConfirm.cancel')}
        actionLabel={t('monitor.modelProbe.disabledConfirm.confirm')}
        actionVariant="primary"
        onOpenChange={handleSingleProbeOpen}
        onAction={confirmSingleProbe}
      />
    </section>
  )
}
