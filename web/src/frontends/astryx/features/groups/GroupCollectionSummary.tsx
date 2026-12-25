import { Badge, Button, Grid } from '@astryxdesign/core'
import { useIntl } from 'react-intl'

import type { GroupCollectionStatus } from '@shared/control/types'

import { useT } from '../../app/i18n'
import type { GroupSummaryItem } from './use-group-summary-items'

function badgeVariant(tone: GroupSummaryItem['tone']): 'success' | 'error' | 'neutral' {
  if (tone === 'success') return 'success'
  if (tone === 'danger') return 'error'
  return 'neutral'
}

/**
 * Summary chips double as the status filter — one tap re-queries the server
 * with `status`, so the counts and the table never disagree.
 */
export function GroupCollectionSummary({
  items,
  status,
  onSelect,
}: {
  items: readonly GroupSummaryItem[]
  status: GroupCollectionStatus | undefined
  onSelect: (status: GroupCollectionStatus | undefined) => void
}) {
  const t = useT()
  const intl = useIntl()

  return (
    <Grid
      columns={{ minWidth: 120 }}
      gap={1}
      role="region"
      aria-label={t('groups.collection.summary.region')}
    >
      {items.map((item) => {
        const active = status === item.value
        return (
          <Button
            key={item.value ?? 'all'}
            type="button"
            variant={active ? 'secondary' : 'ghost'}
            size="sm"
            label={item.label}
            aria-pressed={active}
            endContent={
              <Badge
                variant={badgeVariant(item.tone)}
                label={intl.formatNumber(item.count)}
              />
            }
            onClick={() => onSelect(item.value)}
          />
        )
      })}
    </Grid>
  )
}
