import { Button, Card, HStack, Link, Text, VStack } from '@astryxdesign/core'
import { useLinkProps } from '@tanstack/react-router'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'
import { useId, useRef, useState } from 'react'

interface SectionNavItem {
  id: string
  label: string
  search: SharedRouteQueryRaw | true
  disabled?: boolean
}

export interface SectionNavProps {
  items: readonly SectionNavItem[]
  value: string
  label: string
  caption?: string
  appearance?: 'default' | 'ledger'
  onNavigate: (id: string) => void
  onSelect: (id: string) => void
}

export function SectionNav({
  items,
  value,
  label,
  caption,
  appearance = 'default',
  onSelect,
  onNavigate,
}: SectionNavProps) {
  const [expanded, setExpanded] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const optionsId = `${useId()}-options`
  const current = items.find((item) => item.id === value) ?? items[0]
  const ledger = appearance === 'ledger'

  function select(id: string): void {
    onSelect(id)
    setExpanded(false)
  }

  return (
    <VStack as="nav" gap={2} aria-label={label}>
      {!ledger && (
        <VStack gap={1}>
          <Button
            ref={triggerRef}
            variant="secondary"
            width="100%"
            label={current?.label ?? label}
            type="button"
            aria-expanded={expanded}
            aria-controls={optionsId}
            onClick={() => setExpanded((open) => !open)}
          >
            <HStack align="center" justify="between" width="100%" gap={2}>
              <Text as="span" type="inherit">
                {current?.label}
              </Text>
              <Text as="span" type="inherit" aria-hidden="true">
                ⌄
              </Text>
            </HStack>
          </Button>
          {expanded && (
            <Card padding={1}>
              <VStack as="ul" gap={1} padding={0} id={optionsId}>
                {items.map((item) => (
                  <VStack as="li" key={item.id}>
                    <Button
                      variant={item.id === value ? 'secondary' : 'ghost'}
                      width="100%"
                      label={item.label}
                      type="button"
                      aria-current={item.id === value ? 'page' : undefined}
                      isDisabled={item.disabled}
                      onClick={() => {
                        select(item.id)
                        triggerRef.current?.focus({ preventScroll: true })
                      }}
                    />
                  </VStack>
                ))}
              </VStack>
            </Card>
          )}
        </VStack>
      )}

      {caption !== undefined && (
        <Text as="span" type="label" color="secondary">
          {caption}
        </Text>
      )}
      <VStack as="ul" gap={1} padding={0}>
        {items.map((item) => {
          const isCurrent = item.id === value
          return (
            <VStack as="li" key={item.id}>
              <SectionLink item={item} isCurrent={isCurrent} onNavigate={onNavigate} />
            </VStack>
          )
        })}
      </VStack>
    </VStack>
  )
}

function SectionLink({
  item,
  isCurrent,
  onNavigate,
}: {
  item: SectionNavItem
  isCurrent: boolean
  onNavigate: (id: string) => void
}) {
  const link = useLinkProps({
    to: '.',
    search: item.search,
    resetScroll: false,
    disabled: item.disabled,
    onClick(event) {
      if (
        item.disabled ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      )
        return
      onNavigate(item.id)
    },
  })
  return (
    <Link
      {...(link as Record<string, unknown>)}
      role={item.disabled === true ? 'link' : undefined}
      color={isCurrent ? 'accent' : 'secondary'}
      aria-current={isCurrent ? 'location' : undefined}
      aria-disabled={item.disabled === true ? 'true' : undefined}
    >
      <Text as="span" weight={isCurrent ? 'semibold' : undefined}>
        {item.label}
      </Text>
    </Link>
  )
}
