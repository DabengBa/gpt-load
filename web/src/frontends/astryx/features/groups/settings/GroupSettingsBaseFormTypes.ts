import { type ReactNode } from 'react'

import type { ChannelParamsDto } from '@shared/control/types'
import type { ChannelDto, ChannelFieldDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'

import type { useT } from '../../../app/i18n'

export type BaseFormProps = {
  section: 'general' | 'routing'
  channelId: string
  channels: readonly ChannelDto[]
  selectedChannel: ChannelDto | null
  channelsLoading: boolean
  channelsError: boolean
  paramFields: ChannelFieldDto[]
  params: ChannelParamsDto
  name: string

  baseURLPreview: string
  baseURLVersionWarning?: string
  baseURLMigrationWarning?: string
  baseURLSuggestion: ModelDiscoveryBaseURLSuggestion | null
  baseURLTestPending?: boolean
  baseURLTestResult?: 'success' | 'error' | null
  baseURLTestHint?: string
  savedCredentialUnavailable?: boolean
  temporaryKeyOpen?: boolean
  onTemporaryKeyOpenChange: (open: boolean) => void
  temporaryCredential: string
  onTemporaryCredentialChange: (value: string) => void
  onTestBaseURL: () => void
  onTestBaseURLWithTemporaryKey: () => void
  connectionPanelOpen?: boolean
  groupConnectionSettings?: ReactNode
  onApplyBaseURLSuggestion: (baseURL: string) => void

  enabled: boolean
  enabledPending?: boolean
  pending: boolean
  paramsDisabled?: boolean
  nameError: string
  paramErrors: Record<string, string>
  showTitle?: boolean
  showDescription?: boolean
  unified?: boolean
  hideConnectionFields?: boolean
  headerActionsTarget?: HTMLElement | null
  siteAccessFields: ReactNode
  siteAccessHeader?: ReactNode
  providerField?: ReactNode

  onParamChange: (key: string, value: string | null) => void
  onChannelSelect: (channel: ChannelDto) => void
  onChannelsRetry: () => void
  onNameChange: (value: string) => void

  onSetEnabled: (value: boolean) => void
}

export type BaseFormTranslate = ReturnType<typeof useT>
