import { HStack } from '@astryxdesign/core/HStack'
import { VStack } from '@astryxdesign/core/VStack'
import { Heading } from '@astryxdesign/core/Heading'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Card } from '@astryxdesign/core/Card'
import { useRouter } from '@tanstack/react-router'
import { useEffect, useRef, useSyncExternalStore, type ReactNode } from 'react'

import { useT } from '../i18n'
import { useAppServices } from '../services'
import { useCountdown } from './use-countdown'

// Session-phase gate mirroring classic AuthGate: renders children only for a
// validated session (access_key principals never see adminOnly routes), and
// otherwise shows the validating/locked/network/invalid-response states with
// retry + change-key actions.
export function AuthGate({
  adminOnly = false,
  children,
}: {
  adminOnly?: boolean
  children: ReactNode
}) {
  const services = useAppServices()
  const session = services.authSession
  const state = useSyncExternalStore(session.subscribe, session.getState)
  const router = useRouter()
  const t = useT()
  const countdown = useCountdown(state.retryAfterSeconds)
  const gateRef = useRef<HTMLElement | null>(null)

  const canRenderRoute =
    state.phase === 'validated' && !(state.principalType === 'access_key' && adminOnly)

  useEffect(() => {
    if (state.phase !== 'validated') {
      void session.ensureValidated().catch(() => {})
    }
  }, [session, state.phase])

  useEffect(() => {
    if (state.phase === 'validated' && state.principalType === 'access_key' && adminOnly) {
      void router.navigate({ href: '/', replace: true })
    }
  }, [state.phase, state.principalType, adminOnly, router])

  // Classic moves focus to the retry action once the invalid-response card is
  // on screen.
  useEffect(() => {
    if (state.phase !== 'invalid-response') return
    const retry = gateRef.current?.querySelector<HTMLButtonElement>(
      'button[data-testid="auth-gate-invalid-response-retry"]',
    )
    if (retry?.isConnected) retry.focus()
  }, [state.phase])

  if (canRenderRoute) return children
  if (state.phase === 'validated') return null

  const changeAuthKey = () => {
    services.importRecovery.clear()
    session.clear()
    void router.navigate({ href: '/login', replace: true })
  }
  const retryValidation = () => {
    void session.retryValidation().catch(() => {})
  }

  return (
    <VStack as="main" ref={gateRef} minHeight="60vh" align="center" justify="center" padding={6}>
      <Card width="100%" maxWidth={420} padding={6} aria-labelledby="auth-gate-title">
        <VStack gap={3}>
          <Heading level={1} weight="semibold" id="auth-gate-title">
            {t('common.appName')}
          </Heading>

          {state.phase === 'validating' && <Banner status="info" title={t('auth.checking')} />}

          {state.phase === 'locked' && (
            <>
              <Banner status="warning" title={t('auth.locked', { seconds: countdown.seconds })} />
              <HStack gap={2}>
                <Button
                  variant="secondary"
                  label={t('common.retry')}
                  isDisabled={countdown.active}
                  onClick={retryValidation}
                />
                <Button variant="ghost" label={t('common.changeKey')} onClick={changeAuthKey} />
              </HStack>
            </>
          )}

          {state.phase === 'network-error' && (
            <>
              <Banner status="error" title={t('auth.network')} />
              <HStack gap={2}>
                <Button variant="secondary" label={t('common.retry')} onClick={retryValidation} />
              </HStack>
            </>
          )}

          {state.phase === 'invalid-response' && (
            <>
              <Banner status="error" title={t('auth.invalidResponse')} />
              <HStack gap={2}>
                <Button
                  data-testid="auth-gate-invalid-response-retry"
                  variant="secondary"
                  label={t('common.retry')}
                  onClick={retryValidation}
                />
                <Button variant="ghost" label={t('common.changeKey')} onClick={changeAuthKey} />
              </HStack>
            </>
          )}
        </VStack>
      </Card>
    </VStack>
  )
}
