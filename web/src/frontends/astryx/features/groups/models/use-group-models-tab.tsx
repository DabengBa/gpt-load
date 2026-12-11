import type { Ref } from 'react'

import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'

import type { useT } from '../../../app/i18n'

import type { GroupEditorState, GroupModelsEditorHandle } from '../editor-handles'
import { useGroupModelsTabActions } from './use-group-models-tab-actions'
import { useGroupModelsTabData } from './use-group-models-tab-data'
import { useGroupModelsTabDiscovery } from './use-group-models-tab-discovery'
import { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'
import { useGroupModelsTabViewProps } from './use-group-models-tab-view-props'
import './group-model-rows.css'

export function useGroupModelsTab({
  t,
  discoveryDrawerLabels,
  groupId,
  channelId,
  scheduleChannelId = channelId,
  enabled = true,
  unified = false,
  blocked = false,
  onStateChange,
  ref,
}: {
  t: ReturnType<typeof useT>
  discoveryDrawerLabels: ModelDiscoveryDrawerLabels
  groupId: number
  channelId: string
  scheduleChannelId?: string
  enabled?: boolean
  unified?: boolean
  blocked?: boolean
  onStateChange(state: GroupEditorState): void
  ref?: Ref<GroupModelsEditorHandle>
}) {
  const data = useGroupModelsTabData({ groupId, channelId, enabled })
  const editor = useGroupModelsTabEditorState({ ...data, t, blocked, unified })
  const discovery = useGroupModelsTabDiscovery(editor)
  const actions = useGroupModelsTabActions({ ref, actions: editor, discovery, onStateChange })
  return useGroupModelsTabViewProps({
    t,
    discoveryDrawerLabels,
    groupId,
    scheduleChannelId,
    unified,
    editor,
    discovery,
    actions,
  })
}
