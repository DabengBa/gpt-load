// Lazy-loadable message namespaces shared by both frontends; the classic
// i18n runtime and the Astryx route-meta table both consume this list.
export type MessageNamespace =
  'import' | 'group' | 'access-keys' | 'monitor' | 'models' | 'model-prices' | 'settings'
