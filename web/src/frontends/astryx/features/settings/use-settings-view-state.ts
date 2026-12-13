import { validHeaderRules } from '../../components/header-rule-rows'
import { useState } from 'react'
import { proxyDraftState } from '@shared/control/resources/proxy'
import type { ProxyConfiguredMode, ProxyViewDto } from '@shared/control/types'
import { isValidCORSConfig, type SettingsDraft } from '@shared/domain/settings/settings-patch'

export function useSettingsProxy(proxyConfig: ProxyViewDto | undefined) {
  const [proxyMode, setProxyMode] = useState<ProxyConfiguredMode>('inherit')
  const [proxyEndpoint, setProxyEndpoint] = useState('')
  const [proxyBaseView, setProxyBaseView] = useState<ProxyViewDto>()
  const [lastProxyConfig, setLastProxyConfig] = useState(proxyConfig)
  if (lastProxyConfig !== proxyConfig) {
    setLastProxyConfig(proxyConfig)
    if (proxyConfig !== undefined) {
      setProxyMode(proxyConfig.configured_mode)
      setProxyEndpoint('')
      setProxyBaseView(proxyConfig)
    }
  }
  const proxyState = proxyBaseView
    ? proxyDraftState(proxyBaseView, proxyMode, proxyEndpoint)
    : { dirty: false, invalid: false, value: undefined }
  const resetProxy = () => {
    if (proxyBaseView) {
      setProxyMode(proxyBaseView.configured_mode)
      setProxyEndpoint('')
    }
  }
  return { proxyMode, proxyEndpoint, setProxyMode, setProxyEndpoint, proxyState, resetProxy }
}

function validOverride(
  draft: SettingsDraft | null,
  key: 'header_rules' | 'response_header_rules',
  valid: boolean,
) {
  if (!draft?.overrides.has(key)) return true
  return (
    valid && validHeaderRules(draft.values[key], key === 'header_rules' ? 'request' : 'response')
  )
}

export function useSettingsEditorState(draft: SettingsDraft | null) {
  // Raw editor validity is the only state worth storing here. The effective
  // flags are derived from the draft, so edits and override toggles stay in
  // one commit and no child needs to mirror flags back to this hook.
  const [headerRulesRawValid, setHeaderRulesRawValid] = useState(true)
  const [responseRulesValid, setResponseRulesValid] = useState(true)
  const [headerRulesInvalidEdits, setHeaderRulesInvalidEdits] = useState(false)
  const [responseRulesInvalidEdits, setResponseRulesInvalidEdits] = useState(false)
  const [browserAccessEditorRevision, setBrowserAccessEditorRevision] = useState(0)

  const headerRulesOverridden = draft?.overrides.has('header_rules')
  const [prevHeaderRulesOverridden, setPrevHeaderRulesOverridden] = useState(headerRulesOverridden)
  if (prevHeaderRulesOverridden !== headerRulesOverridden) {
    setPrevHeaderRulesOverridden(headerRulesOverridden)
    if (!headerRulesOverridden) {
      setHeaderRulesRawValid(true)
      setHeaderRulesInvalidEdits(false)
    }
  }
  const responseRulesOverridden = draft?.overrides.has('response_header_rules')
  const [prevResponseRulesOverridden, setPrevResponseRulesOverridden] =
    useState(responseRulesOverridden)
  if (prevResponseRulesOverridden !== responseRulesOverridden) {
    setPrevResponseRulesOverridden(responseRulesOverridden)
    if (!responseRulesOverridden) {
      setResponseRulesValid(true)
      setResponseRulesInvalidEdits(false)
    }
  }

  const headerRulesValid = validOverride(draft, 'header_rules', headerRulesRawValid)
  const corsOverridden = draft?.overrides.has('cors') ?? false
  const corsValid = !corsOverridden || (draft !== null && isValidCORSConfig(draft.values.cors))
  const responseHeaderRulesValid = validOverride(draft, 'response_header_rules', responseRulesValid)
  const browserAccessValid = headerRulesValid && corsValid && responseHeaderRulesValid

  const resetEditors = () => {
    setHeaderRulesRawValid(true)
    setResponseRulesValid(true)
    setHeaderRulesInvalidEdits(false)
    setResponseRulesInvalidEdits(false)
    setBrowserAccessEditorRevision((revision) => revision + 1)
  }
  return {
    browserAccessValid,
    headerRulesValid,
    corsValid,
    responseHeaderRulesValid,

    headerRulesRawValid,
    responseRulesValid,
    setHeaderRulesRawValid,
    setResponseRulesValid,
    headerRulesInvalidEdits,
    responseRulesInvalidEdits,
    setHeaderRulesInvalidEdits,
    setResponseRulesInvalidEdits,
    browserAccessEditorRevision,
    resetEditors,
  }
}
