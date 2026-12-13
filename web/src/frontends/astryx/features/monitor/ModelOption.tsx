import { Tooltip } from '@astryxdesign/core'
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
  onSelect(): void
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
      <button
        type="button"
        className="schedule-model-option"
        aria-label={item.external_model}
        aria-pressed={selected}
        onClick={onSelect}
        onKeyDown={onKeyDown}
      >
        <span ref={nameRef} className="schedule-model-name">
          {item.external_model}
        </span>
        <span className="schedule-model-meta">{item.candidate_count}</span>
      </button>
    </Tooltip>
  )
}
