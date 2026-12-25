import { Button, Grid, Icon, Selector, Stack, Text, TextInput } from '@astryxdesign/core'
import { Search } from 'lucide-react'
import { useIntl } from 'react-intl'

import type { GroupCollectionSort } from '@shared/control/types'

import { useT } from '../../app/i18n'

export interface GroupSortOption {
  value: GroupCollectionSort
  label: string
}

/**
 * Filters live in the URL, not in local state: the input is a draft that the
 * routing hook debounces into `?q=`, so every keystroke stays shareable once
 * it lands.
 */
export function GroupCollectionToolbar({
  searchDraft,
  sort,
  sortOptions,
  itemsShown,
  totalItems,
  showResult,
  hasChangedConditions,
  onSearchChange,
  onSortChange,
  onReset,
}: {
  searchDraft: string
  sort: GroupCollectionSort
  sortOptions: GroupSortOption[]
  itemsShown: readonly unknown[]
  totalItems: number
  showResult: boolean
  hasChangedConditions: boolean
  onSearchChange: (value: string) => void
  onSortChange: (value: string) => void
  onReset: () => void
}) {
  const t = useT()
  const intl = useIntl()

  return (
    <Stack
      direction="vertical"
      gap={2}
      role="group"
      aria-label={t('groups.collection.filters.region')}
    >
      <Grid columns={{ minWidth: 220 }} gap={2} align="end">
        <TextInput
          size="sm"
          label={t('groups.collection.filters.searchLabel')}
          isLabelHidden
          placeholder={t('groups.collection.filters.searchPlaceholder')}
          startIcon={<Icon icon={Search} size="sm" />}
          value={searchDraft}
          hasClear
          onChange={onSearchChange}
        />
        <Selector
          size="sm"
          variant="input"
          label={t('groups.collection.filters.sortLabel')}
          isLabelHidden
          options={sortOptions}
          value={sort}
          onChange={onSortChange}
        />
      </Grid>
      {(showResult || hasChangedConditions) && (
        <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
          {showResult && (
            <Text as="span" type="supporting" color="secondary" aria-live="polite">
              {t('groups.collection.result', {
                shown: intl.formatNumber(itemsShown.length),
                total: intl.formatNumber(totalItems),
              })}
            </Text>
          )}
          {hasChangedConditions && (
            <Button
              variant="ghost"
              size="sm"
              label={t('groups.collection.filters.reset')}
              onClick={onReset}
            />
          )}
        </Stack>
      )}
    </Stack>
  )
}
