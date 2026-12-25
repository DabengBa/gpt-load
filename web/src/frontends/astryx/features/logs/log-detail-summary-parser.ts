export interface ParsedDispatchSummary {
  staticCode: string
  capacityBlocked: boolean
  reasons: Array<[string, number]>
}

const knownDispatchReasonCodes = new Set([
  'access_key_disabled',
  'access_key_expired',
  'protocol_filtered',
  'model_filtered',
  'model_required_by_filter',
  'operation_unsupported',
  'native_route_required',
  'no_route_target',
  'group_disabled',
  'entry_disabled',
  'websocket_disabled',
  'group_filtered',
  'no_available_group',
  'no_credentials',
  'entry_weight_zero',
  'credential_blacklisted',
  'credential_cooldown',
  'credential_not_allowed',
  'no_available_credential',
  'entry_blacklisted',
  'entry_cooldown',
  'tier_demoted',
  'entry_capacity_skipped',
  'entry_skipped',
  'group_skipped',
  'already_tried',
  'capacity_full',
])

export function parseDispatchReasonSummary(raw: string | undefined): ParsedDispatchSummary | null {
  if (!raw) return null
  try {
    const parsed = JSON.parse(raw) as {
      static?: unknown
      capacity_blocked?: unknown
      reasons?: unknown
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null
    const staticCode =
      typeof parsed.static === 'string' && knownDispatchReasonCodes.has(parsed.static)
        ? parsed.static
        : ''
    const capacityBlocked = parsed.capacity_blocked === true
    const reasons: Array<[string, number]> = []
    if (parsed.reasons && typeof parsed.reasons === 'object' && !Array.isArray(parsed.reasons)) {
      for (const [code, count] of Object.entries(parsed.reasons as Record<string, unknown>)) {
        if (
          knownDispatchReasonCodes.has(code) &&
          typeof count === 'number' &&
          Number.isSafeInteger(count) &&
          count > 0
        ) {
          reasons.push([code, count])
        }
      }
      reasons.sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])))
    }
    if (staticCode === '' && !capacityBlocked && reasons.length === 0) return null
    return { staticCode, capacityBlocked, reasons }
  } catch {
    return null
  }
}
