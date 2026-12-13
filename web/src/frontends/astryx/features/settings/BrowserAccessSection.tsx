import * as stylex from '@stylexjs/stylex'
import { useState } from 'react'

import { HeaderRulesEditor } from '../../components/HeaderRulesEditor'
import { SettingBlock } from '../../components/setting-chrome'
import { useT } from '../../app/i18n'
import type { HeaderRulesDto } from '@shared/control/types'
import { setSettingsOverride } from '@shared/domain/settings/settings-patch'
import { SettingsSectionFrame } from './section-tools'
import { useSettingTools, type SettingsSectionProps } from './section-tool-utils'
import { CorsPolicyBlock } from './CorsPolicyBlock'
import { styles } from './parts/browserAccessStyles'

type ToggleableKey = 'header_rules' | 'cors' | 'response_header_rules'

export interface BrowserAccessSectionProps extends SettingsSectionProps {
  resetKey: number

  onHeaderRulesRawValidChange: (value: boolean) => void
  onResponseRulesValidChange: (value: boolean) => void
  onHeaderRulesInvalidEditsChange: (value: boolean) => void
  onResponseRulesInvalidEditsChange: (value: boolean) => void
}

export function BrowserAccessSection({
  resetKey,

  onHeaderRulesRawValidChange,
  onResponseRulesValidChange,
  onHeaderRulesInvalidEditsChange,
  onResponseRulesInvalidEditsChange,
  ...props
}: BrowserAccessSectionProps) {
  const { base, draft, disabled } = props
  const t = useT()
  const tools = useSettingTools(props)

  const [headerRulesEditorResetKey, setHeaderRulesEditorResetKey] = useState(0)
  const [responseEditorResetKey, setResponseEditorResetKey] = useState(0)

  const headerRulesOverridden = draft.overrides.has('header_rules')
  const responseRulesOverridden = draft.overrides.has('response_header_rules')
  const headerRulesPendingRestore =
    !headerRulesOverridden && base.settings.overrides.includes('header_rules')
  const responseRulesPendingRestore =
    !responseRulesOverridden && base.settings.overrides.includes('response_header_rules')

  const headerRules =
    headerRulesOverridden || headerRulesPendingRestore
      ? draft.values.header_rules
      : base.settings.values.header_rules
  const headerRuleCount = Object.keys(headerRules.set).length + headerRules.remove.length
  const responseRules =
    responseRulesOverridden || responseRulesPendingRestore
      ? draft.values.response_header_rules
      : base.settings.values.response_header_rules
  const responseRuleCount = Object.keys(responseRules.set).length + responseRules.remove.length

  // Classic resetKey watch: restore flags and force the editors to rebuild.
  const [seenResetKey, setSeenResetKey] = useState(resetKey)
  if (seenResetKey !== resetKey) {
    setSeenResetKey(resetKey)

    setHeaderRulesEditorResetKey((key) => key + 1)

    setResponseEditorResetKey((key) => key + 1)
  }

  const toggleOverride = (key: ToggleableKey): void => {
    props.publish(key, setSettingsOverride(base.settings, draft, key, !draft.overrides.has(key)))
    if (key === 'header_rules') {
      onHeaderRulesRawValidChange(true)
      onHeaderRulesInvalidEditsChange(false)
      setHeaderRulesEditorResetKey((value) => value + 1)
    }
    if (key === 'response_header_rules') {
      onResponseRulesValidChange(true)
      onResponseRulesInvalidEditsChange(false)
      setResponseEditorResetKey((value) => value + 1)
    }
  }

  const sourceLabel = (overridden: boolean, pendingRestore: boolean): string => {
    if (overridden) return t('settings.runtime.overrideSource')
    if (pendingRestore) return t('settings.runtime.pendingRestoreSource')
    return t('settings.runtime.defaultSource')
  }

  return (
    <SettingsSectionFrame
      id="settings-browser-access"
      title={t('settings.browserAccess.title')}
      description={t('settings.browserAccess.description')}
    >
      <div {...stylex.props(styles.blocks)}>
        <CorsPolicyBlock {...props} onToggle={() => toggleOverride('cors')} />

        <SettingBlock
          title={t('settings.headers.blockTitle')}
          help={t('settings.headers.description')}
          meta={t('settings.headers.ruleCount', { count: headerRuleCount })}
          sourceLabel={sourceLabel(headerRulesOverridden, headerRulesPendingRestore)}
          actionLabel={
            headerRulesOverridden
              ? t('settings.runtime.restoreDefault')
              : t('settings.runtime.override')
          }
          overridden={headerRulesOverridden}
          pendingRestore={headerRulesPendingRestore}
          disabled={disabled}
          onToggle={() => toggleOverride('header_rules')}
        >
          <HeaderRulesEditor
            value={headerRules}
            disabled={disabled || !headerRulesOverridden}
            resetKey={headerRulesEditorResetKey}
            showAdd={headerRulesOverridden}
            onChange={(value: HeaderRulesDto) =>
              tools.update('header_rules', (next) => {
                next.values.header_rules = value
              })
            }
            onValidChange={onHeaderRulesRawValidChange}
            onInvalidEditsChange={onHeaderRulesInvalidEditsChange}
          />
        </SettingBlock>

        <SettingBlock
          title={t('settings.browserAccess.responseHeaders.title')}
          help={t('settings.browserAccess.responseHeaders.description')}
          meta={t('settings.headers.ruleCount', { count: responseRuleCount })}
          sourceLabel={sourceLabel(responseRulesOverridden, responseRulesPendingRestore)}
          actionLabel={
            responseRulesOverridden
              ? t('settings.runtime.restoreDefault')
              : t('settings.runtime.override')
          }
          overridden={responseRulesOverridden}
          pendingRestore={responseRulesPendingRestore}
          disabled={disabled}
          onToggle={() => toggleOverride('response_header_rules')}
        >
          <HeaderRulesEditor
            value={responseRules}
            disabled={disabled || !responseRulesOverridden}
            resetKey={responseEditorResetKey}
            showAdd={responseRulesOverridden}
            validationPolicy="response"
            removeHint={t('settings.browserAccess.responseHeaders.removeHint')}
            onChange={(value: HeaderRulesDto) =>
              tools.update('response_header_rules', (next) => {
                next.values.response_header_rules = value
              })
            }
            onValidChange={onResponseRulesValidChange}
            onInvalidEditsChange={onResponseRulesInvalidEditsChange}
          />
        </SettingBlock>
      </div>
    </SettingsSectionFrame>
  )
}
