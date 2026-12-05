import { createGatewayActionsController } from '@shared/controllers/gateway-actions'
import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../../app/i18n'

export function gatewayFeedbackMessage(visibleFeedback: ReturnType<ReturnType<typeof createGatewayActionsController>['getSnapshot']>['feedback'], quickImportClientLabel: string, t: ReturnType<typeof useT>): string {
    const current = visibleFeedback
    if (!current) return ''
    if (current.target === 'key') {
      return t(
        current.kind === 'success'
          ? 'home.ledger.connection.keyCopied'
          : 'home.ledger.connection.keyCopyFailed',
      )
    }
    if (current.target === 'configuration') {
      return t(
        current.kind === 'success'
          ? 'home.ledger.connection.configurationCopied'
          : 'home.ledger.connection.configurationCopyFailed',
      )
    }
    if (current.target === 'baseUrl' || current.target === 'apiKey') {
      const field = t(`home.ledger.connection.fields.${current.target}` as MessageId)
      return current.kind === 'success'
        ? t('home.ledger.connection.fieldCopied', { field })
        : t('home.ledger.connection.fieldCopyFailed', { field })
    }
    if (current.kind === 'success') {
      return t('home.ledger.connection.quickImportRequested', {
        client: quickImportClientLabel,
      })
    }
    if (current.kind === 'popup-blocked') {
      return t('home.ledger.connection.popupBlocked', { client: quickImportClientLabel })
    }
    return t('home.ledger.connection.quickImportFailed', {
      client: quickImportClientLabel,
    })
}
