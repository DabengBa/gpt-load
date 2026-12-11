import { useEffect, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { accessKeyResources } from '@shared/control/resources/access-keys'

import { useAppServices } from '../../app/services'
import type { AccessKeyCollectionHandle } from '../access-keys/AccessKeyCollection'
import { useAccessKeyCollectionNavigation } from './use-access-key-collection-navigation'
import { useAccessKeyCollectionQueries } from './use-access-key-collection-queries'
import { useAccessKeyRouteModel } from './use-access-key-route-model'

export function useAccessKeyCollection() {
  const queryClient = useQueryClient()
  const { apiClient } = useAppServices()
  const route = useAccessKeyRouteModel()
  const collectionRef = useRef<AccessKeyCollectionHandle | null>(null)
  const navigation = useAccessKeyCollectionNavigation({ route, collectionRef })
  const queries = useAccessKeyCollectionQueries({ apiClient, filters: route.filters })

  useEffect(
    () => () => {
      queryClient.removeQueries({ queryKey: accessKeyResources.collection.queryKey })
    },
    [queryClient],
  )

  // Classic `watch(filters, () => collection.conceal())` — any change to the
  // route-derived filters conceals keys and aborts in-flight reveals, even
  // when the change is external (browser navigation) rather than via
  // navigateCollection below.
  useEffect(() => {
    collectionRef.current?.conceal()
  }, [route.filters])

  return {
    collectionRef,
    pathname: route.pathname,
    credentialsActive: route.credentialsActive,
    settingsPath: route.settingsPath,
    ...queries,
    filters: route.filters,
    drawerOpen: route.drawerOpen,
    drawerRoute: route.drawerRoute,
    searchDraft: route.searchDraft,
    ...navigation,
  }
}
