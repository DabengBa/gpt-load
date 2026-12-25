import { Badge, Button, Divider, Heading, Icon, Stack, Text, VStack } from '@astryxdesign/core'
import { Download, RefreshCw, TriangleAlert } from 'lucide-react'
import { useState } from 'react'

import type { ApiClientWithResponse } from '@shared/http/client'
import { ApiError } from '@shared/http/errors'
import type {
  DebugCaptureSessionDto,
  DebugCaptureStatus,
} from '@shared/control/resources/debug-captures'
import { downloadDebugCapture } from '@shared/control/resources/debug-captures'
import type { MessageId } from '@shared/i18n/message-ids'

import { badgeVariants, type StatusTone } from './log-detail-drawer-model'

type T = (id: MessageId, values?: Record<string, string | number>) => string

const statusMessage: Record<DebugCaptureStatus, MessageId> = {
  downloadable: 'monitor.logs.drawer.capture.downloadable',
  capturing: 'monitor.logs.drawer.capture.capturing',
  incomplete: 'monitor.logs.drawer.capture.incomplete',
  not_available: 'monitor.logs.drawer.capture.notAvailable',
  unavailable: 'monitor.logs.drawer.capture.unavailable',
  disabled: 'monitor.logs.drawer.capture.disabled',
}

const statusTone: Record<DebugCaptureStatus, StatusTone> = {
  downloadable: 'success',
  capturing: 'warning',
  incomplete: 'warning',
  not_available: 'neutral',
  unavailable: 'danger',
  disabled: 'neutral',
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(url)
}

async function requestDebugCapture(
  apiClient: ApiClientWithResponse,
  captureID: string,
): Promise<'downloaded' | 'expired' | 'failed'> {
  try {
    const archive = await downloadDebugCapture(apiClient, captureID)
    triggerDownload(archive, `debug-capture-${captureID}.zip`)
    return 'downloaded'
  } catch (error) {
    return error instanceof ApiError && error.status === 404 ? 'expired' : 'failed'
  }
}

export interface DebugCaptureSectionProps {
  sessions: readonly DebugCaptureSessionDto[]
  status: DebugCaptureStatus
  loading: boolean
  fetchError: boolean
  apiClient: ApiClientWithResponse
  t: T
  onRefresh: () => void
}

export function DebugCaptureSection({
  sessions,
  status,
  loading,
  fetchError,
  apiClient,
  t,
  onRefresh,
}: DebugCaptureSectionProps) {
  const [downloading, setDownloading] = useState(false)
  const [expired, setExpired] = useState(false)
  const [downloadFailed, setDownloadFailed] = useState(false)

  const handleDownload = async (captureID: string) => {
    setDownloading(true)
    setDownloadFailed(false)
    setExpired(false)
    const outcome = await requestDebugCapture(apiClient, captureID)
    if (outcome === 'expired') {
      setExpired(true)
      onRefresh()
    } else if (outcome === 'failed') {
      setDownloadFailed(true)
    }
    setDownloading(false)
  }

  const downloadable = sessions.filter((session) => session.complete)

  return (
    <VStack as="section" gap={3} paddingBlock={4} data-testid="log-detail__capture">
      <Divider />
      <Heading level={3}>{t('monitor.logs.drawer.capture.title')}</Heading>
      <Text as="p" type="supporting" color="secondary" display="block">
        {t('monitor.logs.drawer.capture.description')}
      </Text>
      <Stack direction="horizontal" wrap="wrap" align="center" gap={2}>
        <Badge variant={badgeVariants[statusTone[status]]} label={t(statusMessage[status])} />
        {loading && (
          <Text as="span" type="supporting" color="secondary">
            {t('monitor.logs.drawer.capture.loading')}
          </Text>
        )}
      </Stack>
      {fetchError && (
        <Text as="p" display="block" type="supporting" color="accent" role="status">
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      {expired && (
        <Text as="p" display="block" type="supporting" color="accent" role="status">
          {t('monitor.logs.drawer.capture.expired')}
        </Text>
      )}
      {downloadFailed && (
        <Text as="p" display="block" type="supporting" color="accent" role="status">
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      <Stack direction="horizontal" wrap="wrap" gap={2}>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          icon={<Icon icon={RefreshCw} size="sm" />}
          label={t('monitor.logs.drawer.capture.refresh')}
          onClick={onRefresh}
        />
        {downloadable.map((session) => (
          <Button
            key={session.capture_id}
            type="button"
            variant="secondary"
            size="sm"
            isDisabled={downloading}
            icon={<Icon icon={Download} size="sm" />}
            label={t('monitor.logs.drawer.capture.download')}
            onClick={() => void handleDownload(session.capture_id)}
          />
        ))}
      </Stack>
      {sessions.length > 0 && (
        <Text as="p" type="supporting" color="secondary" display="block">
          {t('monitor.logs.drawer.capture.sessionEvidence')}
        </Text>
      )}
      {sessions
        .flatMap((session) => session.attempts)
        .map((attempt) => (
          <Text
            as="p"
            type="supporting"
            color="secondary"
            display="block"
            key={attempt.capture_attempt_id}
          >
            {attempt.link_state === 'linked' && attempt.logical_attempt_sequence !== null
              ? t('monitor.logs.drawer.capture.linkedAttempt', {
                  sequence: attempt.logical_attempt_sequence,
                })
              : t('monitor.logs.drawer.capture.unlinkedAttempt')}
            {' · '}
            {t('monitor.logs.drawer.capture.storageSequence', {
              sequence: attempt.storage_sequence,
            })}
          </Text>
        ))}
      {status === 'unavailable' && <Icon icon={TriangleAlert} size="sm" />}
    </VStack>
  )
}
