import { Badge, Divider, Heading, Stack, StackItem, Text } from '@astryxdesign/core'
import type { ReactNode } from 'react'

/**
 * Port of the classic ui/PanelHeader: bordered section heading with an
 * optional step chip and trailing actions slot.
 */
export function SectionHeader({
  headingId,
  title,
  description,
  step,
  actions,
}: {
  headingId: string
  title: ReactNode
  description?: ReactNode
  step?: number
  actions?: ReactNode
}) {
  return (
    <Stack as="header" direction="vertical" gap={3}>
      <Stack
        direction="horizontal"
        align={step !== undefined ? 'start' : 'center'}
        justify="between"
        gap={4}
        wrap="wrap"
      >
        <StackItem size="fill">
          <Stack direction="vertical" gap={1}>
            <Heading level={2} id={headingId}>
              <Stack as="span" direction="horizontal" align="center" gap={2} wrap="wrap">
                {step !== undefined && (
                  <Badge variant="info" label={String(step)} aria-hidden="true" />
                )}
                <Text as="span" type="inherit">
                  {title}
                </Text>
              </Stack>
            </Heading>
            {description !== undefined && (
              <Text as="p" type="supporting" color="secondary" display="block">
                {description}
              </Text>
            )}
          </Stack>
        </StackItem>
        {actions !== undefined && (
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            {actions}
          </Stack>
        )}
      </Stack>
      <Divider />
    </Stack>
  )
}
