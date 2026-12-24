import {
  Button,
  Card,
  Grid,
  Icon,
  Selector,
  Stack,
  TextInput,
  Toolbar,
} from '@astryxdesign/core'
import { RefreshCw } from 'lucide-react'
import { useMemo, type FormEvent, type JSX } from 'react'

import type { GroupOptionDto } from '@shared/control/types'
import { usageRanges } from '@shared/control/resources/usage'
import type { UsageFilterDraft, UsageFilterErrors } from '@shared/domain/monitor/usage-filters'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'

export interface UsageFilterBarProps {
  draft: UsageFilterDraft
  errors: UsageFilterErrors
  groups: GroupOptionDto[]
  groupsFailed: boolean
  onFieldChange: (field: keyof UsageFilterDraft, value: string) => void
  onApply: () => void
  onReset: () => void
  refreshPending: boolean
  onRefresh: () => void
  /**
   * Access-key session view: hides the Group selector and swaps the
   * model Selector for a free-text input, matching LogsFilterForm.
   */
  selfScoped?: boolean
}

export function UsageFilterBar({
  draft,
  errors,
  groups,
  groupsFailed,
  onFieldChange,
  onApply,
  onReset,
  refreshPending,
  onRefresh,
  selfScoped,
}: UsageFilterBarProps): JSX.Element {
  const t = useT()

  const rangeOptions = useMemo(
    () =>
      usageRanges.map((value) => ({
        value,
        label: t(`monitor.usage.filters.ranges.${value}` as MessageId),
      })),
    [t],
  )

  function groupOptions() {
    const options = [{ value: '', label: t('monitor.usage.filters.anyGroup') }]
    if (draft.group_id !== '' && !groups.some((group) => String(group.id) === draft.group_id)) {
      options.push({
        value: draft.group_id,
        label: t('monitor.usage.filters.deletedOrUnknownGroup'),
      })
    }
    return [...options, ...groups.map((group) => ({ value: String(group.id), label: group.name }))]
  }

  function modelOptions() {
    const models = [...new Set(groups.flatMap((group) => group.models))].sort((a, b) =>
      a.localeCompare(b),
    )
    const options = [
      { value: '', label: t('monitor.usage.filters.anyModel') },
      ...models.map((model) => ({ value: model, label: model })),
    ]
    if (draft.upstream_model !== '' && !models.includes(draft.upstream_model)) {
      options.push({ value: draft.upstream_model, label: draft.upstream_model })
    }
    return options
  }

  function fieldError(field: keyof UsageFilterErrors): { type: 'error' } | undefined {
    return errors[field] === undefined || errors[field] === '' ? undefined : { type: 'error' }
  }

  const firstError = Object.values(errors).find((value) => value !== undefined && value !== '')

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault()
    onApply()
  }

  const modelLabel = t('monitor.usage.filters.model')
  const groupLabel = t('monitor.usage.filters.group')
  const noMatches = t('monitor.usage.filters.noMatches')
  const errorID =
    errors.group_id !== undefined && errors.group_id !== ''
      ? 'usage-filter-error-group'
      : errors.upstream_model !== undefined && errors.upstream_model !== ''
        ? 'usage-filter-error-model'
        : 'usage-filter-error-client-model'

  return (
    <Card variant="muted" padding={3}>
      <form aria-label={t('monitor.usage.filters.label')} onSubmit={submit}>
        <Stack gap={3}>
          <Grid columns={{ minWidth: 160, max: 4 }} gap={2}>
            <Selector
              label={t('monitor.usage.filters.range')}
              isLabelHidden={false}
              size="sm"
              width="100%"
              options={rangeOptions}
              value={draft.range}
              onChange={(value) => onFieldChange('range', String(value))}
            />
            {selfScoped !== true &&
              (groupsFailed ? (
                <TextInput
                  label={groupLabel}
                  isLabelHidden={false}
                  size="sm"
                  width="100%"
                  value={draft.group_id}
                  onChange={(value) => onFieldChange('group_id', value)}
                  placeholder={t('monitor.usage.filters.groupPlaceholder')}
                  status={fieldError('group_id')}
                  aria-describedby={
                    fieldError('group_id') !== undefined ? 'usage-filter-error-group' : undefined
                  }
                  inputMode="numeric"
                  hasAutoCorrect={false}
                  hasSpellCheck={false}
                />
              ) : (
                <Selector
                  label={groupLabel}
                  isLabelHidden={false}
                  size="sm"
                  width="100%"
                  hasSearch
                  searchPlaceholder={t('monitor.usage.filters.searchGroups')}
                  emptyText={noMatches}
                  emptySearchText={noMatches}
                  options={groupOptions()}
                  value={draft.group_id}
                  onChange={(value) => onFieldChange('group_id', String(value))}
                  status={fieldError('group_id')}
                />
              ))}
            <TextInput
              label={t('monitor.usage.filters.clientModel')}
              isLabelHidden={false}
              size="sm"
              width="100%"
              value={draft.client_model}
              onChange={(value) => onFieldChange('client_model', value)}
              placeholder={t('monitor.usage.filters.modelPlaceholder')}
              status={fieldError('client_model')}
              aria-describedby={
                fieldError('client_model') !== undefined
                  ? 'usage-filter-error-client-model'
                  : undefined
              }
              hasAutoCorrect={false}
              hasSpellCheck={false}
            />
            {selfScoped === true ? (
              <TextInput
                label={modelLabel}
                isLabelHidden={false}
                size="sm"
                width="100%"
                value={draft.upstream_model}
                onChange={(value) => onFieldChange('upstream_model', value)}
                placeholder={t('monitor.usage.filters.modelPlaceholder')}
                status={fieldError('upstream_model')}
                aria-describedby={
                  fieldError('upstream_model') !== undefined
                    ? 'usage-filter-error-model'
                    : undefined
                }
                hasAutoCorrect={false}
                hasSpellCheck={false}
              />
            ) : (
              <Selector
                label={modelLabel}
                isLabelHidden={false}
                size="sm"
                width="100%"
                hasSearch
                searchPlaceholder={t('monitor.usage.filters.searchModels')}
                emptyText={noMatches}
                emptySearchText={noMatches}
                options={modelOptions()}
                value={draft.upstream_model}
                onChange={(value) => onFieldChange('upstream_model', String(value))}
                isDisabled={groupsFailed}
                status={fieldError('upstream_model')}
              />
            )}
          </Grid>

          <Toolbar
            label={t('monitor.usage.filters.label')}
            endContent={
              <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  label={t('monitor.usage.filters.apply')}
                />
                <Button
                  variant="secondary"
                  size="sm"
                  label={t('monitor.usage.filters.reset')}
                  onClick={onReset}
                />
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  isLoading={refreshPending}
                  icon={<Icon icon={RefreshCw} size="sm" />}
                  label={t('monitor.usage.filters.refresh')}
                  onClick={onRefresh}
                />
              </Stack>
            }
          />

          {firstError !== undefined && (
            <InlineNotice id={errorID} tone="danger" appearance="hint">
              {t(firstError as MessageId)}
            </InlineNotice>
          )}
        </Stack>
      </form>
    </Card>
  )
}
