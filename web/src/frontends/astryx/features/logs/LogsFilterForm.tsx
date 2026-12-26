import {
  Badge,
  Button,
  Card,
  DateTimeInput,
  Divider,
  Icon,
  Selector,
  Stack,
  StackItem,
  Text,
  TextInput,
  type ISODateTimeString,
} from '@astryxdesign/core'
import { ListFilter, X } from 'lucide-react'
import { useMemo, type FormEvent, type JSX } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { AccessKeyOptionDto } from '@shared/control/types'
import type { RequestLogFacetsDto } from '@shared/control/resources/request-logs'
import { isValidMonitorText } from '@shared/domain/monitor/filter-validation'
import {
  requestLogStatuses,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import type { MessageId } from '@shared/i18n/message-ids'
import {
  currentTimeZone,
  timeRanges,
  localDateTimeInput,
  resolveDateTimePreset,
  type TimeRange,
} from '@shared/lib/time'

import { useT } from '../../app/i18n'
import { useMediaQuery } from '../../app/use-media-query'
import { InlineNotice } from '../../components/InlineNotice'
import { LogsAdvancedFilterDrawer } from './LogsAdvancedFilterDrawer'

// Classic picker shortcut behaviour: presets only update the draft — Apply
// still validates and commits. Two field writes mirror the classic
// `update:from`/`update:to` emit pair (the parent applies them through
// functional state updates). Module scope keeps the `Date.now()` read out of
// render scope (react-hooks/purity).
function selectPreset(
  preset: TimeRange,
  updateField: (field: keyof LogFilterDraft, value: string) => void,
): void {
  const range = resolveDateTimePreset(preset, Math.floor(Date.now() / 1000) * 1000)
  updateField('from', localDateTimeInput(range.from_ms))
  updateField('to', localDateTimeInput(range.to_ms))
}

export interface AppliedChip {
  key: string
  label: string
}

export interface LogsFilterFormProps {
  draft: LogFilterDraft
  appliedDraft: LogFilterDraft
  errors: LogFilterErrors
  facets: RequestLogFacetsDto | undefined
  channels: ChannelDto[]
  accessKeys: AccessKeyOptionDto[]
  facetsFailed: boolean
  channelsFailed: boolean
  accessKeysFailed: boolean
  appliedChips: AppliedChip[]
  advancedCount: number
  advancedOpen: boolean
  onAdvancedOpenChange: (open: boolean) => void
  onUpdateField: (field: keyof LogFilterDraft, value: string) => void
  onApplyFacet: (field: 'group_id' | 'client_model', value: string) => void
  onRemoveFilter: (key: string) => void
  onApply: () => void
  onReset: () => void
  /**
   * Classic `selfScoped` (access-key session view): hides the Group selector
   * and swaps the client-model Selector for a free-text input; also forwarded
   * to the advanced drawer, which drops the fields a scoped principal cannot
   * filter on.
   */
  selfScoped?: boolean
}

export function LogsFilterForm({
  draft,
  appliedDraft,
  errors,
  facets,
  channels,
  accessKeys,
  facetsFailed,
  channelsFailed,
  accessKeysFailed,
  appliedChips,
  advancedCount,
  advancedOpen,
  onAdvancedOpenChange,
  onUpdateField,
  onApplyFacet,
  onRemoveFilter,
  onApply,
  onReset,
  selfScoped,
}: LogsFilterFormProps): JSX.Element {
  const t = useT()
  const timezone = useMemo(() => currentTimeZone(), [])
  const dirty = Object.keys(draft).some(
    (key) => draft[key as keyof LogFilterDraft] !== appliedDraft[key as keyof LogFilterDraft],
  )

  function groupOptions() {
    const options = [
      { value: '', label: t('monitor.logs.filters.anyGroup') },
      ...(facets?.groups ?? []).map((group) => ({
        value: String(group.id),
        label: group.name || `#${group.id}`,
      })),
    ]
    if (draft.group_id && !options.some((option) => option.value === draft.group_id)) {
      options.push({ value: draft.group_id, label: `#${draft.group_id}` })
    }
    return options
  }

  function clientModelOptions() {
    const models = (facets?.client_models ?? [])
      .map(({ value }) => value)
      .filter(isValidMonitorText)
    const options = [
      { value: '', label: t('monitor.logs.filters.anyClientModel') },
      ...models.map((model) => ({ value: model, label: model })),
    ]
    const pending = draft.client_model
    if (pending !== '' && !models.includes(pending)) {
      options.push({ value: pending, label: pending })
    }
    return options
  }

  function statusOptions() {
    return [
      { value: '', label: t('monitor.logs.filters.anyStatus') },
      ...requestLogStatuses.map((value) => ({
        value,
        label: t(`monitor.logs.status.${value}` as MessageId),
      })),
    ]
  }

  const firstErrorKey = Object.values(errors)[0]
  const isTouchOrNarrow = useMediaQuery('(max-width: 767px), (pointer: coarse)')
  const controlSize = isTouchOrNarrow ? 'md' : 'sm'
  const fieldWidth = isTouchOrNarrow ? '100%' : 220
  const statusWidth = isTouchOrNarrow ? '100%' : 120
  const dateWidth = isTouchOrNarrow ? '100%' : 260

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault()
    onApply()
  }

  return (
    <>
      <Card variant="muted" padding={3} data-logs-filter-form="">
        <form aria-label={t('monitor.logs.filters.label')} onSubmit={submit}>
          <Stack gap={3}>
            {appliedChips.length > 0 && (
              <>
                <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
                  <Text as="span" type="supporting" color="secondary">
                    {t('monitor.logs.filters.applied')}
                  </Text>
                  {appliedChips.map((chip) => (
                    <Button
                      key={chip.key}
                      variant="secondary"
                      size={controlSize}
                      label={chip.label}
                      aria-label={t('monitor.logs.filters.remove', { value: chip.label })}
                      onClick={() => onRemoveFilter(chip.key)}
                      endContent={<Icon icon={X} size="xsm" />}
                    />
                  ))}
                </Stack>
                <Divider />
              </>
            )}

            <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
              {selfScoped !== true && (
                <Selector
                  label={t('monitor.logs.filters.group')}
                  isLabelHidden
                  size={controlSize}
                  width={fieldWidth}
                  hasSearch
                  searchPlaceholder={t('monitor.logs.filters.searchGroups')}
                  emptyText={t('monitor.logs.filters.noMatches')}
                  emptySearchText={t('monitor.logs.filters.noMatches')}
                  options={groupOptions()}
                  value={draft.group_id}
                  onChange={(value) => onApplyFacet('group_id', value)}
                  isDisabled={facetsFailed}
                />
              )}
              {selfScoped === true ? (
                <TextInput
                  label={t('monitor.logs.filters.clientModel')}
                  isLabelHidden
                  size={controlSize}
                  width={fieldWidth}
                  value={draft.client_model}
                  onChange={(value) => onUpdateField('client_model', value)}
                  placeholder={t('monitor.logs.filters.clientModel')}
                  status={
                    errors.client_model !== undefined && errors.client_model !== ''
                      ? { type: 'error' }
                      : undefined
                  }
                  aria-describedby={
                    errors.client_model !== undefined && errors.client_model !== ''
                      ? 'logs-filter-error'
                      : undefined
                  }
                  data-1p-ignore="true"
                  data-lpignore="true"
                  hasAutoCorrect={false}
                  hasSpellCheck={false}
                />
              ) : (
                <Selector
                  label={t('monitor.logs.filters.clientModel')}
                  isLabelHidden
                  size={controlSize}
                  width={fieldWidth}
                  hasSearch
                  searchPlaceholder={t('monitor.logs.filters.searchClientModels')}
                  emptyText={t('monitor.logs.filters.noMatches')}
                  emptySearchText={t('monitor.logs.filters.noMatches')}
                  options={clientModelOptions()}
                  value={draft.client_model}
                  onChange={(value) => onApplyFacet('client_model', value)}
                  isDisabled={facetsFailed}
                  status={
                    errors.client_model !== undefined && errors.client_model !== ''
                      ? { type: 'error' }
                      : undefined
                  }
                />
              )}
              <Selector
                label={t('monitor.logs.filters.status')}
                isLabelHidden
                size={controlSize}
                width={statusWidth}
                options={statusOptions()}
                value={draft.status}
                onChange={(value) => onUpdateField('status', value)}
              />
              <Button
                variant="secondary"
                size={controlSize}
                icon={<Icon icon={ListFilter} size="sm" />}
                label={t('monitor.logs.filters.more')}
                onClick={() => onAdvancedOpenChange(true)}
                endContent={advancedCount > 0 ? <Badge label={advancedCount} /> : undefined}
              />
              <Button
                type="submit"
                variant="primary"
                size={controlSize}
                label={t('monitor.logs.filters.apply')}
              />
              <Button
                variant="secondary"
                size={controlSize}
                label={t('monitor.logs.filters.reset')}
                onClick={onReset}
              />
            </Stack>

            <Stack direction="horizontal" align="end" wrap="wrap" gap={2}>
              {(['from', 'to'] as const).map((field) => (
                <DateTimeInput
                  key={field}
                  label={t(`monitor.logs.filters.${field}`)}
                  size={controlSize}
                  width={dateWidth}
                  hasSeconds
                  hourFormat="24h"
                  value={draft[field] ? (draft[field] as ISODateTimeString) : undefined}
                  onChange={(value) => onUpdateField(field, value ?? '')}
                  status={errors[field] ? { type: 'error' } : undefined}
                />
              ))}
              <StackItem size="fill">
                <Stack
                  direction="horizontal"
                  align="center"
                  justify="between"
                  wrap="wrap"
                  gap={1}
                  role="group"
                  aria-label={t('monitor.logs.filters.quickRanges')}
                >
                  <Stack direction="horizontal" align="center" wrap="wrap" gap={1}>
                    {timeRanges.map((preset) => (
                      <Button
                        key={preset}
                        type="button"
                        variant="ghost"
                        size={controlSize}
                        label={t(`monitor.logs.filters.quick.${preset}` as MessageId)}
                        onClick={() => selectPreset(preset, onUpdateField)}
                      />
                    ))}
                  </Stack>
                  <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
                    {t('monitor.logs.filters.timezone')} · {timezone}
                  </Text>
                </Stack>
              </StackItem>
            </Stack>

            {dirty && (
              <Text as="p" type="supporting" color="secondary" role="status" aria-live="polite">
                {t('monitor.logs.filters.dirty')}
              </Text>
            )}

            {firstErrorKey !== undefined && firstErrorKey !== '' && (
              <InlineNotice id="logs-filter-error" tone="danger" appearance="hint">
                {t(firstErrorKey as MessageId)}
              </InlineNotice>
            )}
          </Stack>
        </form>
      </Card>

      <LogsAdvancedFilterDrawer
        open={advancedOpen}
        draft={draft}
        errors={errors}
        accessKeys={accessKeys}
        channels={channels}
        accessKeysFailed={accessKeysFailed}
        channelsFailed={channelsFailed}
        onOpenChange={onAdvancedOpenChange}
        onUpdateField={onUpdateField}
        onApply={onApply}
        onReset={onReset}
        selfScoped={selfScoped}
      />
    </>
  )
}
