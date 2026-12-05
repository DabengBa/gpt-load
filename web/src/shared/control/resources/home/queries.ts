import type { ApiClient } from '@shared/http/client'
import type { HomeBaseDto, HomeRange, HomeStatisticsDto } from './types'
import type { QueryFunctionContext } from '@tanstack/query-core'
import { projectHomeBase } from './base'
import { projectHomeStatistics } from './statistics'
import { controlQueryKeys } from '@shared/control/query-keys'
import { projectEnum } from '../projector'

export async function getHomeBase(client: ApiClient, signal?: AbortSignal): Promise<HomeBaseDto> {
  return projectHomeBase(await client.request('/api/home', { method: 'GET', signal }))
}

export async function getHomeStatistics(
  client: ApiClient,
  range: HomeRange,
  signal?: AbortSignal,
): Promise<HomeStatisticsDto> {
  const params = new URLSearchParams([['range', range]])
  return projectHomeStatistics(
    await client.request(`/api/home/statistics?${params.toString()}`, {
      method: 'GET',
      signal,
    }),
    range,
  )
}

export function homeBaseQueryOptions(client: ApiClient) {
  return {
    queryKey: controlQueryKeys.home.base(),
    queryFn: ({ signal }: QueryFunctionContext) => getHomeBase(client, signal),
    staleTime: Number.POSITIVE_INFINITY,
    refetchOnMount: 'always' as const,
  }
}

export function homeStatisticsQueryOptions(client: ApiClient, range: HomeRange) {
  const key = controlQueryKeys.home.statistics(range)
  return {
    queryKey: key,
    queryFn: ({ queryKey, signal }: QueryFunctionContext<typeof key>) => {
      const queryRange = projectEnum(queryKey[3], ['24h', '30d'] as const)
      return getHomeStatistics(client, queryRange, signal)
    },
    staleTime: Number.POSITIVE_INFINITY,
    refetchOnMount: 'always' as const,
  }
}
