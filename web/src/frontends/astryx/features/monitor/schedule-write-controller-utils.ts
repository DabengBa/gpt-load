import type { MutableRefObject } from 'react'

import { isModelRouteScheduleRevisionConflict } from '@shared/control/resources/model-route-schedule'
import type { ModelRouteScheduleDetailDto } from '@shared/control/resources/model-route-schedule'

import type { MessageId } from '@shared/i18n/message-ids'
import type { useT } from '../../app/i18n'
import { contextKey } from './schedule-write-target'

export async function runWithCleanup<T>(
  work: () => Promise<T>,
  cleanup: () => void | Promise<void>,
): Promise<T> {
  try {
    return await work()
  } finally {
    await cleanup()
  }
}

export async function runWithErrorCleanup<T>(
  work: () => Promise<T>,
  onError: (error: unknown) => T | Promise<T>,
  cleanup?: () => void | Promise<void>,
): Promise<T> {
  try {
    return await work()
  } catch (error: unknown) {
    return await onError(error)
  } finally {
    if (cleanup !== undefined) await cleanup()
  }
}

export function isCurrentDetail(
  mountedRef: MutableRefObject<boolean>,
  currentDetailRef: MutableRefObject<ModelRouteScheduleDetailDto | undefined>,
  current: ModelRouteScheduleDetailDto,
): boolean {
  return (
    mountedRef.current &&
    currentDetailRef.current !== undefined &&
    contextKey(currentDetailRef.current) === contextKey(current)
  )
}

export function writeResultMessage(
  failure: unknown,
  text: (key: 'conflict') => string,
  t: ReturnType<typeof useT>,
): string {
  const conflict =
    isModelRouteScheduleRevisionConflict(failure) ||
    (failure instanceof Error && failure.message === 'schedule-write-conflict')
  return conflict ? text('conflict') : t('monitor.schedule.detail.writeResultUnknown' as MessageId)
}
