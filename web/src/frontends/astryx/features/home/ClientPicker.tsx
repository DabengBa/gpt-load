import {
  Selector,
  SelectorOption,
  type SelectorOptionData,
  type SelectorSection,
} from '@astryxdesign/core'

import type { AccessProtocol } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import { gatewayClients, type GatewayClientID } from '@shared/domain/home/gateway-clients'

import { useT } from '../../app/i18n'
import { ChannelIcon } from '../../components/ChannelIcon'
import { createClientPickerModel, type ClientPickerItem } from './client-picker-state'

type Option = SelectorOptionData & { client: ClientPickerItem }

export function ClientPicker({
  value,
  protocols,
  disabled = false,
  onChange,
}: {
  value: GatewayClientID
  protocols: readonly AccessProtocol[]
  disabled?: boolean
  onChange: (id: GatewayClientID) => void
}) {
  const t = useT()
  const selectLabel = t('home.ledger.connection.selectClient')
  const labels = {
    clients: Object.fromEntries(
      gatewayClients.map(({ id }) => [id, t(`home.ledger.connection.clients.${id}` as MessageId)]),
    ) as Record<GatewayClientID, string>,
    groups: {
      commandLine: t('home.ledger.connection.groups.commandLine'),
      desktop: t('home.ledger.connection.groups.desktop'),
      web: t('home.ledger.connection.groups.web'),
      unsupported: t('home.ledger.connection.groups.unsupported'),
    },
  }
  const model = createClientPickerModel({ protocols, labels })
  const options: Array<SelectorSection> = model.sections.map((section) => ({
    type: 'section',
    title: section.title,
    options: section.options.map((item) => ({
      value: item.id,
      label: item.searchLabel,
      description: item.description,
      client: item,
    })) as Option[],
  }))

  function renderOption(option: SelectorOptionData) {
    const item = (option as Option).client
    return (
      <SelectorOption
        icon={<ChannelIcon icon={item.icon} mark={item.mark} />}
        label={item.label}
        description={item.description}
        layout="inline"
      />
    )
  }

  return (
    <Selector
      label={selectLabel}
      isLabelHidden
      aria-label={selectLabel}
      options={options}
      value={value}
      onChange={(id) => onChange(id as GatewayClientID)}
      isDisabled={disabled}
      hasSearch
      searchPlaceholder={t('home.ledger.connection.searchClientsPlaceholder')}
      emptySearchText={t('home.ledger.connection.noClientMatches')}
      size="sm"
      variant="secondary"
      renderOption={renderOption}
      renderValue={renderOption}
    />
  )
}
