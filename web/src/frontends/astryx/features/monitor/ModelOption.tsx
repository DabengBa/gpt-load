import { Button, Text, Tooltip } from '@astryxdesign/core'
import { useLayoutEffect, useRef, useState, type JSX, type KeyboardEvent } from 'react'
import type { ModelRouteScheduleIndexItemDto } from '@shared/control/resources/model-route-schedule'

export function ModelOption({
  item,
  selected,
  onSelect,
  onKeyDown,
}: {
  item: ModelRouteScheduleIndexItemDto
  selected: boolean
  onSelect: () => void
  onKeyDown?: (event: KeyboardEvent<HTMLButtonElement>) => void
}): JSX.Element {
  const nameRef = useRef<HTMLSpanElement>(null)
  const [overflowing, setOverflowing] = useState(false)
  useLayoutEffect(() => {
    const name = nameRef.current
    if (!name) return
    const update = () => setOverflowing(name.scrollWidth > name.clientWidth)
    const observer = new ResizeObserver(update)
    observer.observe(name)
    update()
    return () => observer.disconnect()
  }, [item.external_model])

  return (
    <Tooltip content={item.external_model} isEnabled={overflowing} placement="above">
      <Button
        type="button"
        variant={selected ? 'secondary' : 'ghost'}
        size="sm"
        width="100%"
        label={item.external_model}
        data-schedule-model-option=""
        aria-pressed={selected}
        onClick={onSelect}
        onKeyDown={onKeyDown}
        endContent={
          <Text as="span" type="supporting" color="secondary">
            {item.candidate_count}
          </Text>
        }
      >
        <Text
          as="span"
          type="inherit"
          maxLines={1}
          ref={nameRef}
          data-testid="schedule-model-name"
        >
          {item.external_model}
        </Text>
      </Button>
    </Tooltip>
  )
}
