import type {
  HealthProblemCredentialDto,
  RuntimeHealthDto,
} from '@shared/control/resources/health'

type AttentionKind = 'billing' | 'blacklisted'

export type RuntimeAttentionKind =
  | 'checkpoint_degraded'
  | 'request_log_dropped'
  | 'request_log_write_failed'
  | 'debug_capture_error'
  | 'blocked_access_keys'

export interface RuntimeAttentionItem {
  kind: RuntimeAttentionKind
  tone: 'danger' | 'warning'
  count: number
}

export interface AttentionItem {
  kind: AttentionKind
  groupID: number
  groupName: string
  /** 对应凭据数。 */
  value: number
  /** 仅 billing：最早一次自动重探（冷却结束）时刻 */
  cooldownUntilMS?: number
}

/** 首页最多渲染的条数；超过就退化成一行汇总，避免把接入面板挤到折叠线以下。 */
export const attentionRowLimit = 2

/**
 * 把健康响应压成首页「需要处理」要说的话。
 *
 * 冷却一般不报：几分钟内自愈，看完不需要做任何事。billing 是唯一例外——
 * 余额不足要人去充值，冷却期内每次出现都必须浮出来；展示最早一次
 * 自动重探时刻，和凭据列表的恢复语义一致。冷却窗口由系统熔断释放参数
 * blacklist_release_seconds 决定（凭据连续两次余额不足才触发），前端不写死时长。
 *
 */
export function collectAttentionItems(
  blacklisted: readonly HealthProblemCredentialDto[],
  cooldown: readonly HealthProblemCredentialDto[],
): AttentionItem[] {
  const billingByGroup = new Map<number, AttentionItem>()
  for (const credential of cooldown) {
    if (credential.last_failure_category !== 'billing') continue
    const existing = billingByGroup.get(credential.group_id)
    if (existing) {
      existing.value += 1
      const until = credential.cooldown_until_ms
      if (
        until !== null &&
        (existing.cooldownUntilMS === undefined || until < existing.cooldownUntilMS)
      ) {
        existing.cooldownUntilMS = until
      }
      continue
    }
    billingByGroup.set(credential.group_id, {
      kind: 'billing',
      groupID: credential.group_id,
      groupName: credential.group_name,
      value: 1,
      cooldownUntilMS: credential.cooldown_until_ms ?? undefined,
    })
  }
  const billingItems = [...billingByGroup.values()].sort(
    (left, right) => (left.cooldownUntilMS ?? 0) - (right.cooldownUntilMS ?? 0),
  )

  const byGroup = new Map<number, AttentionItem>()
  for (const credential of blacklisted) {
    const existing = byGroup.get(credential.group_id)
    if (existing) {
      existing.value += 1
      continue
    }
    byGroup.set(credential.group_id, {
      kind: 'blacklisted',
      groupID: credential.group_id,
      groupName: credential.group_name,
      value: 1,
    })
  }

  const items = [...byGroup.values()].sort((left, right) => right.value - left.value)

  return [...billingItems, ...items]
}

/** 需要处理的问题总数，用于超限时的汇总文案。 */
export function attentionTotal(items: readonly AttentionItem[]): number {
  return items.reduce((total, item) => total + item.value, 0)
}

/**
 * 提取容易被 200 响应掩盖的运行时静默故障与限额拦截信号。
 * 正常态返回空数组，遵循首页「无事不占位」规则。
 */
export function collectRuntimeAttentionItems(
  health: RuntimeHealthDto | null,
): RuntimeAttentionItem[] {
  if (health === null) return []
  const items: RuntimeAttentionItem[] = []
  if (health.request_log.access_quota_checkpoint_degraded) {
    items.push({
      kind: 'checkpoint_degraded',
      tone: 'danger',
      count: health.request_log.access_quota_checkpoint_write_failure_total,
    })
  }
  if (health.request_log.dropped_total > 0) {
    items.push({
      kind: 'request_log_dropped',
      tone: 'danger',
      count: health.request_log.dropped_total,
    })
  }
  const writeOrRetentionFailures =
    health.request_log.write_failure_total + health.request_log.retention_delete_failure_total
  if (writeOrRetentionFailures > 0) {
    items.push({
      kind: 'request_log_write_failed',
      tone: 'danger',
      count: writeOrRetentionFailures,
    })
  }
  if (health.debug_capture.sweep_failure_total > 0 || health.debug_capture.error.length > 0) {
    items.push({
      kind: 'debug_capture_error',
      tone: 'warning',
      count: health.debug_capture.sweep_failure_total,
    })
  }
  if (health.blocked_access_keys.length > 0) {
    items.push({
      kind: 'blocked_access_keys',
      tone: 'warning',
      count: health.blocked_access_keys.length,
    })
  }
  return items
}
