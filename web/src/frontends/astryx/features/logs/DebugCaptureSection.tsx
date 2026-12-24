import * as stylex from '@stylexjs/stylex'
import { Badge, Button, Heading, Icon, Stack, Text } from '@astryxdesign/core'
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

import { badgeVariants, styles } from './log-detail-drawer.styles'
import type { StatusTone } from './log-detail-drawer.styles'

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
    try {
      const archive = await downloadDebugCapture(apiClient, captureID)
      triggerDownload(archive, `debug-capture-${captureID}.zip`)
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        setExpired(true)
        onRefresh()
      } else {
        setDownloadFailed(true)
      }
    } finally {
      setDownloading(false)
    }
  }

  const downloadable = sessions.filter((session) => session.complete)

  return (
    <section {...stylex.props(styles.section)} data-testid="log-detail__capture">
      <Heading level={3} xstyle={styles.sectionTitle}>
        {t('monitor.logs.drawer.capture.title')}
      </Heading>
      <Text as="p" type="supporting" color="secondary" display="block" xstyle={styles.description}>
        {t('monitor.logs.drawer.capture.description')}
      </Text>
      <Stack direction="horizontal" wrap="wrap" align="center" gap={2} paddingBlockEnd={3}>
        <Badge
          variant={badgeVariants[statusTone[status]]}
          label={t(statusMessage[status])}
          xstyle={styles.badge}
        />
        {loading && (
          <Text as="span" type="supporting" color="secondary">
            {t('monitor.logs.drawer.capture.loading')}
          </Text>
        )}
      </Stack>
      {fetchError && (
        <Text as="p" display="block" role="status" xstyle={styles.captureWarning}>
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      {expired && (
        <Text as="p" display="block" role="status" xstyle={styles.captureWarning}>
          {t('monitor.logs.drawer.capture.expired')}
        </Text>
      )}
      {downloadFailed && (
        <Text as="p" display="block" role="status" xstyle={styles.captureWarning}>
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      <Stack direction="horizontal" wrap="wrap" gap={2} paddingBlockStart={3}>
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
    </section>
  )
}
