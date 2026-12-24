import * as stylex from '@stylexjs/stylex'
import { Button, Badge, Icon, Heading, Text } from '@astryxdesign/core'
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

const captureStyles = stylex.create({
  statusLine: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 8,
    marginBottom: 12,
  },
  feedback: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  warning: {
    color: 'var(--color-danger)',
    fontSize: 'var(--text-sm)',
  },
  actions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 12,
  },
  attemptLine: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 8,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
})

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
      <Text as="p" display="block" xstyle={[styles.description, captureStyles.feedback]}>
        {t('monitor.logs.drawer.capture.description')}
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={captureStyles.statusLine}>
        <Badge
          variant={badgeVariants[statusTone[status]]}
          label={t(statusMessage[status])}
          xstyle={styles.badge}
        />
        {loading && (
          <Text as="span" type="inherit" xstyle={captureStyles.feedback}>
            {t('monitor.logs.drawer.capture.loading')}
          </Text>
        )}
      </Text>
      {fetchError && (
        <Text as="p" display="block" role="status" xstyle={captureStyles.warning}>
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      {expired && (
        <Text as="p" display="block" role="status" xstyle={captureStyles.warning}>
          {t('monitor.logs.drawer.capture.expired')}
        </Text>
      )}
      {downloadFailed && (
        <Text as="p" display="block" role="status" xstyle={captureStyles.warning}>
          {t('monitor.logs.drawer.capture.unavailable')}
        </Text>
      )}
      <Text as="div" type="inherit" display="block" xstyle={captureStyles.actions}>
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
      </Text>
      {sessions.length > 0 && (
        <Text as="p" display="block" xstyle={captureStyles.feedback}>
          {t('monitor.logs.drawer.capture.sessionEvidence')}
        </Text>
      )}
      {sessions
        .flatMap((session) => session.attempts)
        .map((attempt) => (
          <Text
            as="p"
            display="block"
            key={attempt.capture_attempt_id}
            xstyle={captureStyles.attemptLine}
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
