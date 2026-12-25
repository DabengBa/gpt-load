import {
  Button,
  Code,
  Divider,
  HStack,
  Heading,
  Icon,
  Text,
  Tooltip,
  VStack,
} from '@astryxdesign/core'
import { X } from 'lucide-react'

import type { ModelFingerprintResultDto } from '@shared/control/resources/fingerprint'
import type { FingerprintView } from './fingerprint-view-model'
import { formatLocalInstant } from '@shared/lib/format'

export function FingerprintHeader({
  view,
  result,
  pending,
}: {
  view: FingerprintView
  result: ModelFingerprintResultDto | null
  pending: boolean
}) {
  const { t, intl, id, title, close, setOpen } = view
  return (
    <VStack as="header">
      <HStack
        align="center"
        justify="between"
        wrap="wrap"
        gap={3}
        paddingBlock={3}
        paddingInline={5}
      >
        <HStack align="center" wrap="wrap" gap={3}>
          <Heading level={2} id={id + '-title'} tabIndex={-1} data-autofocus="dialog-title">
            {title}
          </Heading>
          {result && (
            <Tooltip content={`${result.group_name || `#${result.group_id}`} / ${result.model}`}>
              <HStack align="center" gap={1.5}>
                <Text as="span" type="supporting" color="secondary" maxLines={1}>
                  {result.group_name || `#${result.group_id}`}
                </Text>
                <Text as="span" type="supporting" color="secondary" aria-hidden="true">
                  /
                </Text>
                <Code>{result.model}</Code>
              </HStack>
            </Tooltip>
          )}
        </HStack>
        <HStack align="center" gap={2}>
          {result && (
            <Text as="span" type="supporting" color="secondary">
              <time
                dateTime={new Date(result.tested_at_ms).toISOString()}
                aria-label={t('monitor.modelFingerprint.fields.detectedAt')}
              >
                {formatLocalInstant(result.tested_at_ms, intl.locale)}
              </time>
            </Text>
          )}
          <Button
            variant="ghost"
            size="sm"
            isIconOnly
            label={close}
            icon={<Icon icon={X} size="sm" />}
            isDisabled={pending}
            onClick={() => setOpen(false)}
          />
        </HStack>
      </HStack>
      <Divider />
    </VStack>
  )
}
