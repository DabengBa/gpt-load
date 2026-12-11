import type { useGroupModelProbe } from './use-group-model-probe'

type GroupModelProbeData = Omit<ReturnType<typeof useGroupModelProbe>, 'dialogs'>

export function pickGroupModelProbeData(probe: GroupModelProbeData) {
  return {
    supportsModelFingerprint: probe.supportsModelFingerprint,
    nativeProbeProtocols: probe.nativeProbeProtocols,
    probeProtocolOptions: probe.probeProtocolOptions,
    probeProtocol: probe.probeProtocol,
    setProbeProtocol: probe.setProbeProtocol,
    probePending: probe.probePending,
    probeRowTarget: probe.probeRowTarget,
    probeRow: probe.probeRow,
    fingerprintRowTarget: probe.fingerprintRowTarget,
    fingerprintRunning: probe.fingerprintRunning,
    fingerprintRow: probe.fingerprintRow,
  }
}
