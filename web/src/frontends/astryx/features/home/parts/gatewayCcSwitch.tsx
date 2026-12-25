import { Button, Grid, Stack, Text, TextInput } from '@astryxdesign/core'
import { ccSwitchTargets, type CCSwitchTargetID } from '@shared/domain/home/gateway-clients'
import type { MessageId } from '@shared/i18n/message-ids'
import { ChannelIcon } from '../../../components/ChannelIcon'
import { monoInputStyle } from '../../../components/mono-input-style'
import type { useT } from '../../../app/i18n'

export function GatewayCcSwitch({
  t,
  ccSwitchTargetID,
  ccSwitchModel,
  selectedProtocolSet,
  quickImportRequiresModel,
  actionBusy,
  onSelectTarget,
  onModelChange,
}: {
  t: ReturnType<typeof useT>
  ccSwitchTargetID: CCSwitchTargetID
  ccSwitchModel: string
  selectedProtocolSet: Set<string>
  quickImportRequiresModel: boolean
  actionBusy: boolean
  onSelectTarget: (id: CCSwitchTargetID) => void
  onModelChange: (value: string) => void
}) {
  return (
    <Grid columns={{ minWidth: 220 }} gap={3} align="end">
      <Stack direction="vertical" gap={2}>
        <Text as="span" type="supporting" color="secondary">
          {t('home.ledger.connection.targetApplication')}
        </Text>
        <Stack
          direction="horizontal"
          gap={2}
          wrap="wrap"
          role="group"
          aria-label={t('home.ledger.connection.targetApplication')}
        >
          {ccSwitchTargets.map((target) => {
            const selected = target.id === ccSwitchTargetID
            return (
              <Button
                key={target.id}
                variant={selected ? 'primary' : 'secondary'}
                size="sm"
                type="button"
                label={t(`home.ledger.connection.ccSwitchTargets.${target.id}` as MessageId)}
                icon={<ChannelIcon icon={target.icon} mark={target.mark} />}
                isDisabled={actionBusy || !selectedProtocolSet.has(target.requiredProtocol)}
                aria-pressed={selected}
                onClick={() => onSelectTarget(target.id)}
              />
            )
          })}
        </Stack>
      </Stack>

      <Stack direction="vertical" gap={2}>
        <Text as="span" type="supporting" color="secondary">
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
          controlStyle={monoInputStyle}
        />
      </Stack>
    </Grid>
  )
}
