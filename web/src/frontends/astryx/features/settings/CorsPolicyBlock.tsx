import { Text } from '@astryxdesign/core'
import { SettingBlock } from '../../components/setting-chrome'
import { useT } from '../../app/i18n'
import type { SettingsSectionProps } from './section-tool-utils'
import { CorsPolicyFields } from './CorsPolicyFields'
import { styles } from './parts/browserAccessStyles'

export function CorsPolicyBlock({
  onToggle,
  ...props
}: SettingsSectionProps & { onToggle: () => void }) {
  const { base, draft, disabled } = props
  const t = useT()
  const corsOverridden = draft.overrides.has('cors')
  const corsPendingRestore = !corsOverridden && base.settings.overrides.includes('cors')
  const cors = corsOverridden ? draft.values.cors : base.settings.values.cors
  const sourceLabel = (overridden: boolean, pendingRestore: boolean): string => {
    if (overridden) return t('settings.runtime.overrideSource')
    if (pendingRestore) return t('settings.runtime.pendingRestoreSource')
    return t('settings.runtime.defaultSource')
  }
  return (
    <SettingBlock
      title={t('settings.browserAccess.cors.title')}
      help={t('settings.browserAccess.cors.description')}
      sourceLabel={sourceLabel(corsOverridden, corsPendingRestore)}
      actionLabel={
        corsOverridden ? t('settings.runtime.restoreDefault') : t('settings.runtime.override')
      }
      overridden={corsOverridden}
      pendingRestore={corsPendingRestore}
      disabled={disabled}
      onToggle={onToggle}
    >
      {corsOverridden ? (
        <CorsPolicyFields {...props} cors={cors} />
      ) : (
        <Text as="p" display="block" xstyle={styles.summary}>
          {cors.enabled
            ? t('settings.browserAccess.cors.enabledSummary', {
                count: cors.allowed_origins.length,
              })
            : t('settings.browserAccess.cors.disabledSummary')}
        </Text>
      )}
    </SettingBlock>
  )
}
