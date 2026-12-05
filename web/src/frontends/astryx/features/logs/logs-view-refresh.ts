export function useLogsViewRefresh({
  invalidAffinityKey,
  isAccessKey,
  logsQuery,
  facetsQuery,
}: {
  invalidAffinityKey: string | undefined
  isAccessKey: boolean
  logsQuery: { refetch: () => Promise<unknown> }
  facetsQuery: { refetch: () => Promise<unknown> }
}) {
  return async function refreshLogs(): Promise<void> {
    if (invalidAffinityKey !== undefined) return
    await Promise.all([logsQuery.refetch(), ...(!isAccessKey ? [facetsQuery.refetch()] : [])])
  }
}
