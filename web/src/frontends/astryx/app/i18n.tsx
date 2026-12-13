import { InternationalizationProvider } from '@astryxdesign/core/i18n'

import astryxZhCN from '@astryxdesign/core/locales/zh-CN.json'
import { useCallback, useSyncExternalStore, type ReactNode } from 'react'
import { IntlProvider, useIntl, type IntlConfig, type PrimitiveType } from 'react-intl'

import type { MessageId } from '@shared/i18n/message-ids'
import type { AppI18n } from './i18n-store'

// Dev/test fail fast on MISSING_TRANSLATION/FORMAT errors (mirrors classic's
// dev missing-handler); production logs and keeps rendering fallbacks.
const onIntlError: NonNullable<IntlConfig['onError']> = (error) => {
  if (!import.meta.env.PROD) throw error
  console.error(`[i18n] ${error.code}: ${error.message}`)
}

const astryxCatalogs = {
  'zh-CN': astryxZhCN,
}

export function AppI18nProviders({ i18n, children }: { i18n: AppI18n; children: ReactNode }) {
  const snap = useSyncExternalStore(i18n.subscribe, i18n.getSnapshot)
  return (
    <IntlProvider
      locale={snap.locale}
      messages={snap.messages}
      onError={onIntlError}
      // An authored empty string is a real translation (vue-i18n returns ''
      // for it), not a missing one — e.g. en-US quotaResetSuffix.
      fallbackOnEmptyString={false}
    >
      <InternationalizationProvider locale={snap.locale} messages={astryxCatalogs}>
        {children}
      </InternationalizationProvider>
    </IntlProvider>
  )
}

// Catalogs are plain ICU (verify-i18n-icu parses every message; no XML/rich
// tags), so values are primitives and formatMessage returns a string.
export type TValues = Record<string, PrimitiveType>

export function useT() {
  const intl = useIntl()
  return useCallback(
    (id: MessageId, values?: TValues): string => intl.formatMessage({ id }, values) as string,
    [intl],
  )
}
