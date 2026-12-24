import type { Ref } from 'react'
import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'

import { useT } from '../../../app/i18n'
import type { GroupEditorState, GroupModelsEditorHandle } from '../editor-handles'
import { buildDiscoveryDrawerLabels } from './group-model-discovery-labels'
import { GroupModelsTabView } from './GroupModelsTabView'
import { useGroupModelsTab } from './use-group-models-tab'

/**
 * Classic features/groups/models/GroupModelsTab.vue — model list editor with
 * discovery drawer, probe dialog, sync dialog and unified-mode save reporting.
 */
export function GroupModelsTab({
  groupId,
  channelId,
  scheduleChannelId = channelId,
  enabled = true,
  unified = false,
  blocked = false,
  onStateChange,
  ref,
}: {
  groupId: number
  channelId: string
  scheduleChannelId?: string
  enabled?: boolean
  unified?: boolean
  blocked?: boolean
  onStateChange: (state: GroupEditorState) => void
  ref?: Ref<GroupModelsEditorHandle>
}) {
  const t = useT()
  const discoveryDrawerLabels: ModelDiscoveryDrawerLabels = {
    ...buildDiscoveryDrawerLabels(t),
    selectedDetail: (selected, available) =>
      t('group.modelEditor.drawer.selectedDetail', { selected, available }),
    legendLabel: t('group.modelEditor.drawer.legendLabel'),
    pricingLegend: t('group.modelEditor.drawer.pricingLegend'),
  }
  const viewProps = useGroupModelsTab({
    t,
    discoveryDrawerLabels,
    groupId,
    channelId,
    scheduleChannelId,
    enabled,
    unified,
    blocked,
    onStateChange,
    ref,
  })
  return <GroupModelsTabView {...viewProps} />
}
