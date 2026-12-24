import { Timestamp, Tooltip } from '@astryxdesign/core'

import { formatISOInstant } from '@shared/lib/format'
import { currentTimeZone } from '@shared/lib/time'

// Live relative timestamp powered by Astryx Timestamp; falls back to a custom
// Tooltip wrapper when callers supply a domain-specific tooltip string.
export function RelativeInstant({
  instant,
  emptyLabel,
  hint = false,
  tooltipContent,
}: {
  instant: number | null
  emptyLabel: string
  hint?: boolean
  tooltipContent?: string
}) {
  if (instant === null) return <>{emptyLabel}</>
  const iso = formatISOInstant(instant)
  if (iso === undefined) return <>{emptyLabel}</>
  const timezoneID = currentTimeZone()

  if (tooltipContent !== undefined) {
    return (
      <Tooltip content={tooltipContent}>
        <Timestamp
          value={iso}
          format="relative"
          timezoneID={timezoneID}
          isLive
          hasTooltip={false}
          tabIndex={hint ? 0 : undefined}
        />
      </Tooltip>
    )
  }

  return (
    <Timestamp
      value={iso}
      format="relative"
      timezoneID={timezoneID}
      isLive
      hasTooltip
    />
  )
}
