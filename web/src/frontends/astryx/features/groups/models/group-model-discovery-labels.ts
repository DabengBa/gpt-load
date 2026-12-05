import type { MessageId } from '@shared/i18n/message-ids'
import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'

import type { TValues } from '../../../app/i18n'

type Translate = (id: MessageId, values?: TValues) => string

export function buildDiscoveryDrawerLabels(
  t: Translate,
): Omit<ModelDiscoveryDrawerLabels, 'selectedDetail' | 'legendLabel' | 'pricingLegend'> {
  return {
    title: t('group.modelEditor.drawer.title'),
    description: t('group.modelEditor.drawer.description'),
    close: t('group.modelEditor.drawer.close'),
    loading: t('group.modelEditor.drawer.loading'),
    search: t('group.modelEditor.drawer.search'),
    clearSearch: t('group.modelEditor.clearSearch'),
    filterLabel: t('group.modelEditor.drawer.filterLabel'),
    filterUnadded: t('group.modelEditor.drawer.filterAvailable'),
    filterAll: t('group.modelEditor.drawer.filterAll'),
    alreadyAdded: t('group.modelEditor.drawer.alreadyAdded'),
    unadded: t('group.modelEditor.drawer.filterAvailable'),
    noMatches: t('group.modelEditor.drawer.noMatches'),
    empty: t('group.modelEditor.drawer.empty'),
    selected: (count) => t('group.modelEditor.drawer.selected', { count }),

    selectAll: t('group.modelEditor.drawer.selectAll'),
    deselectAll: t('group.modelEditor.drawer.deselectAll'),
    retry: t('common.retry'),
    cancel: t('common.cancel'),
    confirm: t('group.modelEditor.drawer.confirm'),
    pricingStatus: {
      pending: t('group.modelEditor.pricingStatus.pending'),
      configured: t('group.modelEditor.pricingStatus.configured'),
    },
    pricingDiscovered: (source) => t('group.modelEditor.pricingStatus.discovered', { source }),
    sources: {
      catalog: t('group.modelEditor.sources.catalog'),
      live: t('group.modelEditor.sources.live'),
    },
  }
}
