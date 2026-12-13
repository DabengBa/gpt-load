import * as stylex from '@stylexjs/stylex'
import { TextInput } from '@astryxdesign/core'
import { ccSwitchTargets, type CCSwitchTargetID } from '@shared/domain/home/gateway-clients'
import type { MessageId } from '@shared/i18n/message-ids'
import { ChannelIcon } from '../../../components/ChannelIcon'
import type { useT } from '../../../app/i18n'
import { styles } from './gatewayConnectionStyles'

export function GatewayCcSwitch({
  t,
  ccSwitchTargetID,
  ccSwitchModel,
  selectedProtocolSet,
  tightViewport,
  quickImportRequiresModel,
  actionBusy,
  onSelectTarget,
  onModelChange,
}: {
  t: ReturnType<typeof useT>
  ccSwitchTargetID: CCSwitchTargetID
  ccSwitchModel: string
  selectedProtocolSet: Set<string>
  tightViewport: boolean
  quickImportRequiresModel: boolean
  actionBusy: boolean
  onSelectTarget(id: CCSwitchTargetID): void
  onModelChange(value: string): void
}) {
  return (
    <div {...stylex.props(styles.ccSwitchOptions)}>
      <div {...stylex.props(styles.ccSwitchTarget)}>
        <span {...stylex.props(styles.label)}>{t('home.ledger.connection.targetApplication')}</span>
        <div
          {...stylex.props(styles.targets)}
          role="group"
          aria-label={t('home.ledger.connection.targetApplication')}
        >
          {ccSwitchTargets.map((target) => (
            <button
              key={target.id}
              {...stylex.props(
                styles.target,
                target.id === ccSwitchTargetID && styles.targetSelected,
              )}
              type="button"
              disabled={actionBusy || !selectedProtocolSet.has(target.requiredProtocol)}
              aria-pressed={target.id === ccSwitchTargetID}
              onClick={() => onSelectTarget(target.id)}
            >
              <span {...stylex.props(styles.targetIcon)}>
                <ChannelIcon icon={target.icon} mark={target.mark} />
              </span>
              <span>{t(`home.ledger.connection.ccSwitchTargets.${target.id}` as MessageId)}</span>
            </button>
          ))}
        </div>
      </div>

      <div {...stylex.props(styles.ccSwitchModel)}>
        <span {...stylex.props(styles.label)}>
          {t('home.ledger.connection.primaryModel')}
          {quickImportRequiresModel && ` · ${t('home.ledger.connection.required')}`}
        </span>
        <TextInput
          id="cc-switch-primary-model"
          label={t('home.ledger.connection.primaryModel')}
          isLabelHidden
          placeholder={t('home.ledger.connection.modelPlaceholder')}
          value={ccSwitchModel}
          onChange={onModelChange}
          isDisabled={actionBusy}
          {...({ maxLength: 200, spellCheck: false } as const)}
          size="sm"
          controlXstyle={[styles.modelInput, tightViewport && styles.modelInputTight]}
        />
      </div>
    </div>
  )
}
