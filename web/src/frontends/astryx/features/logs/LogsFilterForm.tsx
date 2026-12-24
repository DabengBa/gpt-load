import * as stylex from '@stylexjs/stylex'
import { Button, DateTimeInput, Selector, TextInput, type ISODateTimeString, Icon, Text } from '@astryxdesign/core'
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
import { LogsAdvancedFilterDrawer } from './LogsAdvancedFilterDrawer'

// The control row wraps when needed and drops to a two-column grid
// (controls span full width) at 560px. The <=860px touch-target bump on buttons is covered theme-wide by
// the gptload theme adaptation (width below md=861).

const NARROW = '@media (max-width: 560px)'

const styles = stylex.create({
  // Classic .logs-filter — sunken card shell around the bar.
  form: {
    display: 'grid',
    minWidth: 0,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-card)',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  chips: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlock: 'var(--space-2)',
    paddingInline: 'var(--space-2-5)',
  },
  chipsLabel: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  // Classic .logs-filter__chip — pill button with a trailing remove icon.
  chip: {
    display: 'inline-flex',
    minHeight: 24,
    alignItems: 'center',
    gap: 5,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: {
      default: 'var(--color-border-control)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text-faint)' },
    },
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-surface)',
    color: {
      default: 'var(--color-text-muted)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
    },
    paddingBlock: 2,
    paddingInline: 'var(--space-2)',
    fontSize: 'var(--text-label-xs)',
    cursor: 'pointer',
  },
  row: {
    display: {
      default: 'flex',
      [NARROW]: 'grid',
    },
    gridTemplateColumns: {
      default: 'none',
      [NARROW]: 'repeat(2, minmax(0, 1fr))',
    },
    minWidth: 0,
    alignItems: {
      default: 'center',
      [NARROW]: 'stretch',
    },
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    padding: 'var(--space-2-5)',
  },

  // Field wrappers carry the classic fixed/flex widths; controls fill them
  // via width="100%". At <=560px each spans the full two-column grid row.
  fixedField: {
    display: 'block',
    minWidth: 0,
    gridColumn: {
      default: 'auto',
      [NARROW]: '1 / -1',
    },
  },
  fieldGroup: {
    width: {
      default: 220,
      [NARROW]: '100%',
    },
  },
  fieldModel: {
    display: 'block',
    flexGrow: 0,
    flexShrink: 1,
    flexBasis: 180,
    minWidth: {
      default: 130,
      [NARROW]: 0,
    },
    width: {
      default: 220,
      [NARROW]: '100%',
    },
    gridColumn: {
      default: 'auto',
      [NARROW]: '1 / -1',
    },
  },
  fieldStatus: {
    width: {
      default: 108,
      [NARROW]: '100%',
    },
  },
  // Classic .logs-filter__count — the badge inside the "More filters" button.
  count: {
    display: 'inline-flex',
    minWidth: 18,
    height: 18,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
    fontSize: 'var(--text-sm)',
  },
  // Presets keep their intrinsic labels and wrap instead of shrinking.
  presets: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 2,
    paddingBlock: 'var(--space-1-75)',
  },
  preset: {
    flexShrink: 0,
  },
  timezone: {
    marginInlineStart: 'auto',
    paddingInlineStart: 'var(--space-2)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    whiteSpace: 'nowrap',
  },
  error: {
    marginTop: -2,
    marginBottom: 'var(--space-2)',
    marginInline: 'var(--space-2-5)',
    color: 'var(--color-danger)',
    fontSize: 'var(--text-label-xs)',
  },
  timeRow: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'end',
    gap: 'var(--space-2)',
    padding: 'var(--space-2-5)',
    paddingTop: 0,
  },
  timeField: {
    flexGrow: 0,
    flexShrink: 1,
    flexBasis: { default: 300, [NARROW]: '100%' },
    minWidth: 0,
  },
  timeSummary: {
    margin: 0,
    paddingInline: 'var(--space-2-5)',
    paddingBottom: 'var(--space-2)',
    fontSize: 'var(--text-label-xs)',
    color: 'var(--color-text-muted)',
    overflowWrap: 'anywhere',
  },
  actions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    gridColumn: '1 / -1',
  },
})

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

/**
 * Quick request-log filter bar — classic LogsFilterForm.vue. The
 * Time presets update the draft and Apply commits the range. SearchableSelect maps
 * to Selector hasSearch; AppSelect to Selector; compact size to `sm`. DS
 * selector labels stay hidden (`isLabelHidden`); date editors retain visible
 * labels. Each `label` supplies the accessible name. Failure flags
 * only disable their inputs (the single host-level InlineFeedback carries the
 * notice, same as classic) and the first draft error keeps the classic
 * `role="alert"` summary line.
 */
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

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault()
    onApply()
  }

  return (
    <>
      <form
        {...stylex.props(styles.form)}
        aria-label={t('monitor.logs.filters.label')}
        onSubmit={submit}
      >
        {appliedChips.length > 0 && (
          <Text as="div" type="inherit" display="block" xstyle={styles.chips}>
            <Text as="span" type="inherit" xstyle={styles.chipsLabel}>{t('monitor.logs.filters.applied')}</Text>
            {appliedChips.map((chip) => (
              <Button
                key={chip.key}
                variant="ghost"
                size="sm"
                xstyle={styles.chip}
                label={chip.label}
                aria-label={t('monitor.logs.filters.remove', { value: chip.label })}
                onClick={() => onRemoveFilter(chip.key)}
                endContent={<Icon icon={X} size="xsm" />}
              />
            ))}
          </Text>
        )}

        <Text as="div" type="inherit" display="block" xstyle={styles.row}>
          {selfScoped !== true && (
            <Text as="div" type="inherit" display="block" xstyle={[styles.fixedField, styles.fieldGroup]}>
              <Selector
                label={t('monitor.logs.filters.group')}
                isLabelHidden
                size="sm"
                width="100%"
                hasSearch
                searchPlaceholder={t('monitor.logs.filters.searchGroups')}
                emptyText={t('monitor.logs.filters.noMatches')}
                emptySearchText={t('monitor.logs.filters.noMatches')}
                options={groupOptions()}
                value={draft.group_id}
                onChange={(value) => onApplyFacet('group_id', value)}
                isDisabled={facetsFailed}
              />
            </Text>
          )}
          <Text as="div" type="inherit" display="block" xstyle={styles.fieldModel}>
            {selfScoped === true ? (
              <TextInput
                label={t('monitor.logs.filters.clientModel')}
                isLabelHidden
                size="sm"
                width="100%"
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
                size="sm"
                width="100%"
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
          </Text>
          <Text as="div" type="inherit" display="block" xstyle={[styles.fixedField, styles.fieldStatus]}>
            <Selector
              label={t('monitor.logs.filters.status')}
              isLabelHidden
              size="sm"
              width="100%"
              options={statusOptions()}
              value={draft.status}
              onChange={(value) => onUpdateField('status', value)}
            />
          </Text>
          <Text as="div" type="inherit" display="block" xstyle={styles.actions}>
            <Button
              variant="secondary"
              size="sm"
              icon={<Icon icon={ListFilter} size="sm" />}
              label={t('monitor.logs.filters.more')}
              onClick={() => onAdvancedOpenChange(true)}
              endContent={
                advancedCount > 0 ? (
                  <Text as="span" type="inherit" xstyle={styles.count}>{advancedCount}</Text>
                ) : undefined
              }
            />
            <Button
              type="submit"
              variant="primary"
              size="sm"
              label={t('monitor.logs.filters.apply')}
            />
            <Button
              variant="secondary"
              size="sm"
              label={t('monitor.logs.filters.reset')}
              onClick={onReset}
            />
          </Text>
        </Text>

        <Text as="div" type="inherit" display="block" xstyle={styles.timeRow}>
          {(['from', 'to'] as const).map((field) => (
            <Text as="div" type="inherit" display="block" key={field} xstyle={styles.timeField}>
              <DateTimeInput
                label={t(`monitor.logs.filters.${field}`)}
                size="sm"
                width="100%"
                hasSeconds
                hourFormat="24h"
                value={draft[field] ? (draft[field] as ISODateTimeString) : undefined}
                onChange={(value) => onUpdateField(field, value ?? '')}
                status={errors[field] ? { type: 'error' } : undefined}
              />
            </Text>
          ))}
          <Text
            as="div"
            type="inherit"
            display="block"
            xstyle={styles.presets}
            role="group"
            aria-label={t('monitor.logs.filters.quickRanges')}
          >
            {timeRanges.map((preset) => (
              <Button
                key={preset}
                type="button"
                variant="ghost"
                size="sm"
                label={t(`monitor.logs.filters.quick.${preset}` as MessageId)}
                xstyle={styles.preset}
                onClick={() => selectPreset(preset, onUpdateField)}
              />
            ))}
            <Text as="span" type="inherit" xstyle={styles.timezone}>
              {t('monitor.logs.filters.timezone')} · {timezone}
            </Text>
          </Text>
        </Text>
        {dirty && (
          <Text as="div" type="inherit" display="block" role="status" aria-live="polite" xstyle={styles.timeSummary}>
            {t('monitor.logs.filters.dirty')}
          </Text>
        )}

        {firstErrorKey !== undefined && firstErrorKey !== '' && (
          <Text as="p" display="block" id="logs-filter-error" xstyle={styles.error} role="alert">
            {t(firstErrorKey as MessageId)}
          </Text>
        )}
      </form>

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
