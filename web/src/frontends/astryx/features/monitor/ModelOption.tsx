import * as stylex from '@stylexjs/stylex'
import { Button, Tooltip, Text } from '@astryxdesign/core'
import { useLayoutEffect, useRef, useState, type JSX, type KeyboardEvent } from 'react'
import type { ModelRouteScheduleIndexItemDto } from '@shared/control/resources/model-route-schedule'

const MOBILE = '@media (max-width: 767px)'

const styles = stylex.create({
  option: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    minWidth: 0,
    width: '100%',
    boxSizing: 'border-box',
    minHeight: { default: 'var(--control-sm)', [MOBILE]: 'var(--touch-target)' },
    paddingBlock: '6px',
    paddingInline: '8px',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'transparent',
    borderRadius: 'var(--radius-control)',
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-interactive-hover)',
      },
    },
    color: 'var(--color-text)',
    font: 'inherit',
    fontSize: 'var(--text-meta)',
    textAlign: 'left',
    cursor: 'pointer',
    outline: { default: null, ':focus-visible': '2px solid var(--color-text)' },
    outlineOffset: { default: null, ':focus-visible': '-2px' },
  },
  optionSelected: {
    backgroundColor: 'var(--color-action-soft)',
    fontWeight: 650,
  },
  name: {
    flex: '1',
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  meta: {
    flex: 'none',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    fontVariantNumeric: 'tabular-nums',
  },
})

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
        variant="ghost"
        label={item.external_model}
        xstyle={[styles.option, selected && styles.optionSelected]}
        data-schedule-model-option=""
        aria-pressed={selected}
        onClick={onSelect}
        onKeyDown={onKeyDown}
      >
        <Text as="span" type="inherit" ref={nameRef} xstyle={styles.name} data-testid="schedule-model-name">
          {item.external_model}
        </Text>
        <Text as="span" type="inherit" xstyle={styles.meta}>{item.candidate_count}</Text>
      </Button>
    </Tooltip>
  )
}
