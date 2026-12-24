import { Heading, Stack, Text } from '@astryxdesign/core'
import type { ReactNode } from 'react'

/** Section chrome matching the `.settings-section` heading+rows shape. */
export function SettingsSectionFrame({
  id,
  title,
  description,
  children,
}: {
  id: string
  title: string
  description: string
  children: ReactNode
}) {
  return (
    <Stack as="section" id={id} tabIndex={-1} gap={4}>
      <Stack as="header" gap={1}>
        <Heading level={2}>{title}</Heading>
        <Text as="p" type="supporting" color="secondary">
          {description}
        </Text>
      </Stack>
      <Stack gap={1}>{children}</Stack>
    </Stack>
  )
}
