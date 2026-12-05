import type { AppLocale } from '@shared/preferences/locale'
import type { MessageNamespace } from '@shared/i18n/namespaces'
import { catalogLoader, flattenMessages } from '@shared/i18n/catalogs'

export function createAppCatalogs() {
  const catalogs = new Map<string, Record<string, string>>()
  const pending = new Map<string, Promise<void>>()

  async function ensure(locale: AppLocale, namespace: 'core' | MessageNamespace) {
    const identity = `${locale}:${namespace}`
    if (catalogs.has(identity)) return
    const existing = pending.get(identity)
    if (existing) return existing
    const request = (async () => {
      const module = await catalogLoader(locale, namespace)()
      catalogs.set(identity, flattenMessages(module.default))
    })().finally(() => pending.delete(identity))
    pending.set(identity, request)
    return request
  }

  async function ensureMerged(locale: AppLocale, namespace: 'core' | MessageNamespace) {
    if (locale === 'en-US') {
      await ensure(locale, namespace)
    } else {
      await Promise.all([ensure('en-US', namespace), ensure(locale, namespace)])
    }
  }

  return {
    catalogs,
    ensureMerged,
    async ensureRegistered(
      locale: AppLocale,
      namespaces: Iterable<MessageNamespace>,
    ) {
      let count: number
      do {
        count = 0
        const registered: Array<'core' | MessageNamespace> = ['core']
        for (const namespace of namespaces) {
          registered.push(namespace)
          count += 1
        }
        await Promise.all(
          registered.map((namespace) => ensureMerged(locale, namespace)),
        )
      } while (count !== [...namespaces].length)
    },
  }
}
