import * as stylex from '@stylexjs/stylex'
import { AlertDialog, Button, Icon, Heading, VStack, Text } from '@astryxdesign/core'
import { TriangleAlert } from 'lucide-react'
import type { JSX } from 'react'
import { StickySaveBar } from '../../components/StickySaveBar'
import { ModelProbeScopeDialog } from '../models/ModelProbeScopeDialog'
import { ScheduleFeedback } from './ScheduleFeedback'
import { contextKey } from './schedule-write-target'
import { ScheduleDetailTable } from './ScheduleDetailTable'
import { scheduleRowConfig } from './schedule-detail-row-model'
import { styles } from './parts/schedulePanelDetailStyles'

import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
export function SchedulePanelDetailSections(props: SchedulePanelDetailViewProps): JSX.Element {
  const {
    t,
    text,
    contextControl,
    detail,
    loading,
    error,
    stale,
    draftMap,
    invalidInputs,
    saveStatus,
    saveError,
    pending,
    writeBlocks,
    probeScopes,
    probeScopeOpen,
    pendingProbe,
    observedLabel,
    rows,
    scheduleTableRef,
    dirty,
    invalid,
    setProbeScopeOpen,
    onRefresh,
    discard,
    save,
    confirmSingleProbe,
    handleSingleProbeOpen,
    probeVisibleRows,
    confirmProbeAll,
    confirmProbeEnabled,
  } = props
  const config = detail === undefined ? undefined : scheduleRowConfig(props, detail)
  return (
    <section {...stylex.props(styles.detail)} aria-labelledby="schedule-detail-title">
      <Heading level={2} id="schedule-detail-title" xstyle={styles.srOnly}>
        {text('title')}
      </Heading>
      <ScheduleDetailHeader
        t={t}
        text={text}
        contextControl={contextControl}
        observedLabel={observedLabel}
        error={error}
        pending={pending}
        loading={loading}
        onRefresh={onRefresh}
        rows={rows}
        probeScopes={probeScopes}
        probeVisibleRows={probeVisibleRows}
      />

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
          <ScheduleDetailFeedback
            t={t}
            text={text}
            detail={detail}
            stale={stale}
            saveError={saveError}
            writeBlocks={writeBlocks}
            onRefresh={onRefresh}
          />
          {config !== undefined && (
            <ScheduleDetailTable config={config} rows={rows} scheduleTableRef={scheduleTableRef} />
          )}
          <ScheduleDetailSaveBar
            t={t}
            text={text}
            detail={detail}
            draftMap={draftMap}
            invalidInputs={invalidInputs}
            saveStatus={saveStatus}
            saveError={saveError}
            pending={pending}
            writeBlocks={writeBlocks}
            dirty={dirty}
            invalid={invalid}
            onRefresh={onRefresh}
            discard={discard}
            save={save}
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

function ScheduleDetailFeedback({
  t,
  text,
  detail,
  stale,
  saveError,
  writeBlocks,
  onRefresh,
}: Pick<
  SchedulePanelDetailViewProps,
  't' | 'text' | 'stale' | 'saveError' | 'writeBlocks' | 'onRefresh'
> & { detail: NonNullable<SchedulePanelDetailViewProps['detail']> }): JSX.Element {
  return (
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
        <Text as="div" type="inherit" display="block"
          xstyle={styles.inlineDanger}
          role="alert"
          aria-live="assertive"
          aria-atomic="true"
        >
          <Text as="span" type="inherit" xstyle={styles.inlineGlyph} aria-hidden="true">
            <Icon icon={TriangleAlert} size="sm" />
          </Text>
          <Text as="span" type="inherit" xstyle={styles.inlineMessage}>
            {writeBlocks.get(contextKey(detail))?.kind === 'unknown'
              ? t('monitor.schedule.detail.writeResultUnknown')
              : saveError}
          </Text>
          {writeBlocks.get(contextKey(detail))?.kind !== 'unknown' && (
            <Text as="div" type="inherit" display="block" xstyle={styles.inlineAction}>
              <Button
                variant="ghost"
                size="sm"
                xstyle={styles.linkButton}
                label={text('refreshToResolve')}
                onClick={onRefresh}
              />
            </Text>
          )}
        </Text>
      )}
    </>
  )
}

function ScheduleDetailSaveBar({
  t,
  text,
  detail,
  draftMap,
  invalidInputs,
  saveStatus,
  saveError,
  pending,
  writeBlocks,
  dirty,
  invalid,
  onRefresh,
  discard,
  save,
}: Pick<
  SchedulePanelDetailViewProps,
  | 't'
  | 'text'
  | 'draftMap'
  | 'invalidInputs'
  | 'saveStatus'
  | 'saveError'
  | 'pending'
  | 'writeBlocks'
  | 'dirty'
  | 'invalid'
  | 'onRefresh'
  | 'discard'
  | 'save'
> & { detail: NonNullable<SchedulePanelDetailViewProps['detail']> }): JSX.Element {
  return (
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
          <Text as="span" type="inherit">{text('saved')}</Text>
        ) : dirty ? (
          <Text as="span" type="inherit">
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
          </Text>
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
            onClick={() => save()}
          />
        </>
      }
    />
  )
}

function ScheduleDetailHeader({
  t,
  text,
  contextControl,
  observedLabel,
  error,
  pending,
  loading,
  onRefresh,
  rows,
  probeScopes,
  probeVisibleRows,
}: Pick<
  SchedulePanelDetailViewProps,
  | 't'
  | 'text'
  | 'contextControl'
  | 'observedLabel'
  | 'error'
  | 'pending'
  | 'loading'
  | 'onRefresh'
  | 'rows'
  | 'probeScopes'
  | 'probeVisibleRows'
>): JSX.Element {
  return (
    <VStack as="header" xstyle={styles.header}>
      {contextControl}
      <Text as="div" type="inherit" display="block" xstyle={styles.headerActions}>
        {observedLabel !== '' && <Text as="span" type="inherit" xstyle={styles.observed}>{observedLabel}</Text>}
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
      </Text>
    </VStack>
  )
}
