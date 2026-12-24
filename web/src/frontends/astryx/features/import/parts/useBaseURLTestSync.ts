import { useEffect, useRef } from 'react'

export interface BaseURLTestSyncProps {
  signature: string
  onInvalidate: () => void
}

export function useBaseURLTestSync({ signature, onInvalidate }: BaseURLTestSyncProps): void {
  const previousRef = useRef(signature)

  useEffect(() => {
    if (previousRef.current === signature) return
    previousRef.current = signature
    onInvalidate()
  }, [signature, onInvalidate])
}
