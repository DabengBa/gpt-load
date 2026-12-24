import { Button, TextInput, Text } from '@astryxdesign/core'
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
  onSelectTarget: (id: CCSwitchTargetID) => void
  onModelChange: (value: string) => void
}) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.ccSwitchOptions}>
      <Text as="div" type="inherit" display="block" xstyle={styles.ccSwitchTarget}>
        <Text as="span" type="inherit" xstyle={styles.label}>{t('home.ledger.connection.targetApplication')}</Text>
        <Text as="div" type="inherit" display="block"
          xstyle={styles.targets}
          role="group"
          aria-label={t('home.ledger.connection.targetApplication')}
        >
          {ccSwitchTargets.map((target) => (
            <Button
              key={target.id}
              variant="ghost"
              size="sm"
              type="button"
              label={t(`home.ledger.connection.ccSwitchTargets.${target.id}` as MessageId)}
              icon={
                <Text as="span" type="inherit" xstyle={styles.targetIcon}>
                  <ChannelIcon icon={target.icon} mark={target.mark} />
                </Text>
              }
              xstyle={[styles.target, target.id === ccSwitchTargetID && styles.targetSelected]}
              isDisabled={actionBusy || !selectedProtocolSet.has(target.requiredProtocol)}
              aria-pressed={target.id === ccSwitchTargetID}
              onClick={() => onSelectTarget(target.id)}
            />
          ))}
        </Text>
      </Text>

      <Text as="div" type="inherit" display="block" xstyle={styles.ccSwitchModel}>
        <Text as="span" type="inherit" xstyle={styles.label}>
          {t('home.ledger.connection.primaryModel')}
          {quickImportRequiresModel && ` · ${t('home.ledger.connection.required')}`}
        </Text>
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
      </Text>
    </Text>
  )
}
