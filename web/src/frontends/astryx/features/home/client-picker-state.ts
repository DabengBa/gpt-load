import type { AccessProtocol } from '@shared/control/types'
import {
  clientGroup,
  gatewayClients,
  type GatewayClientGroup,
  type GatewayClientID,
} from '@shared/domain/home/gateway-clients'

const clientPickerGroupOrder = ['commandLine', 'desktop', 'web', 'unsupported'] as const

export type ClientPickerSectionKey = GatewayClientGroup | 'unsupported'

export interface ClientPickerItem {
  id: GatewayClientID
  icon: string
  mark: string
  label: string
  searchLabel: string
  description?: string

  sectionKey: ClientPickerSectionKey
}

export interface ClientPickerSection {
  key: ClientPickerSectionKey
  title: string
  options: ClientPickerItem[]
}

export interface ClientPickerModel {
  items: ClientPickerItem[]
  sections: ClientPickerSection[]
}

export interface ClientPickerLabels {
  clients: Record<GatewayClientID, string>
  groups: Record<ClientPickerSectionKey, string>
}

function createItem(
  client: (typeof gatewayClients)[number],
  protocols: readonly AccessProtocol[],
  labels: ClientPickerLabels,

): ClientPickerItem {
  const label = labels.clients[client.id]
  const searchTerms = [label, client.id, ...client.searchTerms]
  const sectionKey: ClientPickerSectionKey = client.requiredProtocol && !protocols.includes(client.requiredProtocol)
    ? 'unsupported'
    : clientGroup(client.kind)

  // The renderer supplies the clean visible label; this field carries aliases
  // because Astryx's built-in `hasSearch` filters only by `option.label`.
  const searchLabel = [...new Set(searchTerms)].join(' ')
  return {
    id: client.id,
    icon: client.icon,
    mark: client.mark,
    label,
    searchLabel,
    description: sectionKey === 'unsupported' ? labels.groups.unsupported : undefined,
    sectionKey,
  }
}

export function createClientPickerModel({
  protocols,
  labels,
}: {
  protocols: readonly AccessProtocol[]
  labels: ClientPickerLabels
}): ClientPickerModel {
  const items = gatewayClients
    .map((client) => createItem(client, protocols, labels))

  const sections: ClientPickerSection[] = []
  for (const key of clientPickerGroupOrder) {
    const options = items.filter((item) => item.sectionKey === key)
    if (options.length > 0) {
      sections.push({ key, title: labels.groups[key], options })
    }
  }
  return { items: sections.flatMap((section) => section.options), sections }
}
