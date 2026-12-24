import { createAppCatalogs } from './i18nLoader'
import type { MessageNamespace } from '@shared/i18n/namespaces'
import { getBrowserLocale, localeStorageKey, type AppLocale } from '@shared/preferences/locale'

interface I18nSnapshot {
  readonly locale: AppLocale
  // Flattened dict for react-intl: en-US merged first, active locale overlaid
  // per namespace — same net fallback as classic's fallbackLocale='en-US'.
  readonly messages: Record<string, string>
}

export interface AppI18n {
  subscribe: (listener: () => void) => () => void
  getSnapshot: () => I18nSnapshot
  getLocale: () => AppLocale
  setLocale: (locale: AppLocale) => Promise<void>
  ensureNamespaces: (namespaces: readonly MessageNamespace[]) => Promise<void>
}

function persistLocale(storage: Storage | undefined, locale: AppLocale): void {
  try {
    storage?.setItem(localeStorageKey, locale)
  } catch {
    // Persistence failures do not change the active in-memory preference.
  }
}

function resolveStorage(): Storage | undefined {
  try {
    return window.localStorage
  } catch {
    return undefined
  }
}

export async function createAppI18n(): Promise<AppI18n> {
  const storage = resolveStorage()
  const locale = getBrowserLocale()
  persistLocale(storage, locale)

  const appCatalogs = createAppCatalogs()
  const { catalogs, ensureMerged } = appCatalogs
  const ensureRegisteredCatalogs = (...args: Parameters<typeof appCatalogs.ensureRegistered>) =>
    appCatalogs.ensureRegistered(...args)
  const listeners = new Set<() => void>()
  const namespacesToLoad = new Set<MessageNamespace>()
  let requestedLocale = locale
  let snapshot: I18nSnapshot = { locale, messages: {} }

  // Publish only complete locale catalogs, including already cached fallbacks.
  const emit = (targetLocale: AppLocale) => {
    const messages: Record<string, string> = {}
    for (const namespace of ['core' as const, ...namespacesToLoad]) {
      Object.assign(
        messages,
        catalogs.get(`en-US:${namespace}`),
        catalogs.get(`${targetLocale}:${namespace}`),
      )
    }
    snapshot = { locale: targetLocale, messages }
    document.documentElement.lang = targetLocale
    for (const listener of listeners) listener()
  }

  async function ensureRegistered(targetLocale: AppLocale) {
    await ensureRegisteredCatalogs(targetLocale, namespacesToLoad)
  }

  await ensureMerged(locale, 'core')
  emit(locale)

  return {
    subscribe(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    getSnapshot() {
      return snapshot
    },
    getLocale() {
      return snapshot.locale
    },
    async setLocale(nextLocale) {
      requestedLocale = nextLocale
      persistLocale(storage, nextLocale)
      await ensureRegistered(nextLocale)
      if (requestedLocale !== nextLocale) return
      emit(nextLocale)
    },
    async ensureNamespaces(namespaces) {
      for (const namespace of namespaces) namespacesToLoad.add(namespace)
      // Navigation can finish while a locale change is pending. Its consumers
      // still need catalogs for the committed locale until that change publishes.
      let targetLocale: AppLocale
      do {
        targetLocale = snapshot.locale
        await ensureRegistered(targetLocale)
      } while (targetLocale !== snapshot.locale)
      emit(targetLocale)
    },
  }
}
