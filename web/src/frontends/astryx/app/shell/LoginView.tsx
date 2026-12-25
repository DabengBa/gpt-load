import {
  Banner,
  Button,
  Card,
  Center,
  Code,
  Collapsible,
  Grid,
  Heading,
  HStack,
  Icon,
  IconButton,
  InputGroup,
  Text,
  TextInput,
  VStack,
} from '@astryxdesign/core'
import { useRouter, useSearch } from '@tanstack/react-router'
import { Eye, EyeOff } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'

import { ApiError, NetworkError } from '@shared/http/errors'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../i18n'
import { useAppServices } from '../services'
import { safeRedirect } from '../safe-redirect'
import { useMediaQuery } from '../use-media-query'
import { useCountdown } from './use-countdown'

type Feedback = 'invalid' | 'locked' | 'network' | 'invalid-response'

function useLoginFocus(active: boolean) {
  const [feedback, setFeedback] = useState<Feedback>()
  const inputRef = useRef<HTMLInputElement | null>(null)
  const wasLocked = useRef(false)
  function focusKeyInput(): void {
    try {
      inputRef.current?.focus({ preventScroll: true })
    } catch {
      inputRef.current?.focus()
    }
  }
  useEffect(() => {
    if (wasLocked.current && !active && feedback === 'locked') {
      setFeedback(undefined)
      focusKeyInput()
    }
    wasLocked.current = active && feedback === 'locked'
  }, [active, feedback, setFeedback])
  useEffect(() => {
    focusKeyInput()
  }, [])
  return { inputRef, focusKeyInput, feedback, setFeedback }
}

function useLoginRoute() {
  const router = useRouter()
  const search = useSearch({ strict: false }) as { redirect?: string; help?: string }
  const redirect = typeof search.redirect === 'string' ? search.redirect : undefined
  const helpOpen = search.help === 'auth'

  function setHelpOpen(open: boolean): void {
    if (open === helpOpen) return
    const params = new URLSearchParams()
    if (redirect !== undefined) params.set('redirect', redirect)
    if (open) params.set('help', 'auth')
    const qs = params.toString()
    void router.navigate({
      href: `${pagePath('login')}${qs === '' ? '' : `?${qs}`}`,
    })
  }
  return { router, redirect, helpOpen, setHelpOpen }
}

function loginFeedbackMessage(
  t: ReturnType<typeof useT>,
  fieldError: string,
  feedback: Feedback | undefined,
  seconds: number,
): string {
  if (fieldError !== '') return fieldError
  switch (feedback) {
    case 'invalid':
      return t('auth.invalid')
    case 'locked':
      return t('auth.locked', { seconds })
    case 'network':
      return t('auth.network')
    case 'invalid-response':
      return t('auth.invalidResponse')
    default:
      return ''
  }
}

function loginFailure(error: unknown): Feedback {
  if (error instanceof NetworkError) return 'network'
  if (error instanceof ApiError) {
    if (error.code === 'UNAUTHORIZED') return 'invalid'
    if (error.code === 'AUTH_LOCKED') return 'locked'
  }
  return 'invalid-response'
}

function useLogin() {
  const services = useAppServices()
  const session = services.authSession
  const t = useT()
  const { router, redirect, helpOpen, setHelpOpen } = useLoginRoute()
  const [candidate, setCandidate] = useState('')
  const [visible, setVisible] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [fieldError, setFieldError] = useState('')
  const countdown = useCountdown(1)
  const { inputRef, focusKeyInput, feedback, setFeedback } = useLoginFocus(countdown.active)

  const controlsDisabled = submitting || (feedback === 'locked' && countdown.active)

  function handleInput(): void {
    setFieldError('')
    if (feedback !== 'locked') setFeedback(undefined)
  }

  async function submit(): Promise<void> {
    if (candidate === '') {
      setFieldError(t('auth.required'))
      focusKeyInput()
      return
    }
    if (/\s/u.test(candidate)) {
      setFieldError(t('auth.invalidFormat'))
      focusKeyInput()
      return
    }
    if (controlsDisabled) return

    setSubmitting(true)
    setFieldError('')
    setFeedback(undefined)
    try {
      await session.login(candidate)
      const target = safeRedirect(router, redirect)
      services.importRecovery.sweep()
      const preserveRecovery =
        session.getPrincipalType() === 'admin' && target.startsWith(pagePath('import'))
      if (!preserveRecovery) services.importRecovery.clear()
      // safeRedirect only returns manifest route paths, which the SPA owns —
      // replace keeps /login out of history.
      void router.navigate({ href: target, replace: true })
    } catch (error: unknown) {
      const failure = loginFailure(error)
      setFeedback(failure)
      if (failure === 'locked' && error instanceof ApiError)
        countdown.reset(error.retryAfterSeconds ?? 1)
    }
    setSubmitting(false)
  }

  async function retryFromHelp(): Promise<void> {
    if (candidate === '') {
      focusKeyInput()
      return
    }
    await submit()
  }

  function onSubmit(event: FormEvent): void {
    event.preventDefault()
    void submit()
  }

  return {
    candidate,
    setCandidate,
    visible,
    setVisible,
    submitting,
    controlsDisabled,
    feedback,
    fieldError,
    seconds: countdown.seconds,
    inputRef,
    handleInput,
    helpOpen,
    setHelpOpen,
    retryFromHelp,
    onSubmit,
  }
}

export function LoginView() {
  const { inputRef, ...login } = useLogin()
  return <LoginBody login={login} inputRef={inputRef} />
}

function LoginBody({
  login,
  inputRef,
}: {
  login: Omit<ReturnType<typeof useLogin>, 'inputRef'>
  inputRef: ReturnType<typeof useLogin>['inputRef']
}) {
  const t = useT()
  const { candidate, visible, submitting, controlsDisabled } = login
  const feedbackMessage = loginFeedbackMessage(t, login.fieldError, login.feedback, login.seconds)
  const feedbackTone = login.feedback === 'locked' ? 'warning' : 'error'
  const compact = useMediaQuery('(max-width: 767px)')
  return (
    <VStack
      as="main"
      aria-labelledby={compact ? 'login-title' : 'login-intro-title'}
      padding={compact ? 3 : 6}
    >
      <Center width="100%" minHeight={compact ? undefined : 'calc(100vh - 152px)'}>
        <Card width="100%" maxWidth={1120} padding={0}>
          <Grid columns={compact ? 1 : 2} gap={0}>
            {!compact && (
              <VStack
                as="section"
                justify="center"
                gap={6}
                padding={8}
                aria-labelledby="login-intro-title"
              >
                <VStack gap={3}>
                  <Heading level={1} id="login-intro-title">
                    {t('auth.headline')}
                  </Heading>
                  <Text as="p" display="block" color="secondary">
                    {t('auth.lead')}
                  </Text>
                </VStack>

                <VStack as="ol" gap={4} padding={0}>
                  {([1, 2, 3] as const).map((number) => (
                    <HStack as="li" key={number} gap={3} align="start">
                      <Text as="span" type="code" color="secondary" aria-hidden>
                        {String(number).padStart(2, '0')}
                      </Text>
                      <VStack gap={0.5}>
                        <Text as="span" weight="semibold">
                          {t(`auth.capabilities.${number}.title`)}
                        </Text>
                        <Text as="p" display="block" type="supporting" color="secondary">
                          {t(`auth.capabilities.${number}.description`)}
                        </Text>
                      </VStack>
                    </HStack>
                  ))}
                </VStack>
              </VStack>
            )}

            <VStack
              as="section"
              justify="center"
              gap={compact ? 2 : 5}
              padding={compact ? 4 : 8}
              aria-labelledby="login-title"
            >
              <VStack gap={1.5}>
                <Heading level={compact ? 1 : 2} id="login-title">
                  {t('auth.loginTitle')}
                </Heading>
                <Text as="p" display="block" type="supporting" color="secondary">
                  {t('auth.loginDescription')}
                </Text>
              </VStack>

              <form noValidate onSubmit={login.onSubmit}>
                <VStack gap={3}>
                  <InputGroup label={t('auth.keyLabel')} isDisabled={controlsDisabled}>
                    <TextInput
                      label=""
                      htmlName="auth-key"
                      type={visible ? 'text' : 'password'}
                      autoComplete="current-password"
                      hasAutoFocus
                      placeholder={compact ? undefined : t('auth.keyPlaceholder')}
                      aria-describedby="auth-feedback"
                      isDisabled={controlsDisabled}
                      value={candidate}
                      onChange={(value) => {
                        login.setCandidate(value)
                        login.handleInput()
                      }}
                      ref={inputRef}
                    />
                    <IconButton
                      label={visible ? t('auth.conceal') : t('auth.reveal')}
                      icon={
                        visible ? <Icon icon={EyeOff} size="sm" /> : <Icon icon={Eye} size="sm" />
                      }
                      variant="ghost"
                      size="sm"
                      isDisabled={controlsDisabled}
                      onClick={() => login.setVisible((current) => !current)}
                    />
                  </InputGroup>

                  {feedbackMessage !== '' && (
                    <VStack id="auth-feedback">
                      <Banner status={feedbackTone} title={feedbackMessage} />
                    </VStack>
                  )}

                  <Button
                    type="submit"
                    variant="primary"
                    width="100%"
                    label={submitting ? t('auth.submitting') : t('auth.submit')}
                    isLoading={submitting}
                    isDisabled={controlsDisabled}
                  />

                  <Text as="p" display="block" type="supporting" color="secondary">
                    {t('auth.sessionNotePrefix')}
                    <Code>localStorage</Code>
                    {t('auth.sessionNoteSuffix')}
                  </Text>
                </VStack>
              </form>

              <Collapsible
                trigger={t('auth.help.title')}
                isOpen={login.helpOpen}
                onOpenChange={login.setHelpOpen}
              >
                <VStack gap={3} paddingBlockStart={2}>
                  <VStack gap={0.5}>
                    <Text as="span" type="label" weight="semibold">
                      {t('auth.help.accessKeyTitle')}
                    </Text>
                    <Text as="p" display="block" type="supporting" color="secondary">
                      {t('auth.help.accessKeyDescription')}
                    </Text>
                  </VStack>
                  <VStack gap={0.5}>
                    <Text as="span" type="label" weight="semibold">
                      {t('auth.help.environmentTitle')}
                    </Text>
                    <Text as="p" display="block" type="supporting" color="secondary">
                      {t('auth.help.environmentDescription', { key: 'AUTH_KEY' })}
                    </Text>
                  </VStack>
                  <VStack gap={0.5}>
                    <Text as="span" type="label" weight="semibold">
                      {t('auth.help.fileTitle')}
                    </Text>
                    <Text as="p" display="block" type="supporting" color="secondary">
                      {t('auth.help.fileDescription', {
                        path: '${DATA_DIR}/auth.key',
                        containerPath: '/app/data/auth.key',
                      })}
                    </Text>
                  </VStack>
                  <VStack gap={0.5}>
                    <Text as="span" type="label" weight="semibold">
                      {t('auth.help.dockerTitle')}
                    </Text>
                    <Text as="p" display="block" type="supporting" color="secondary">
                      {t('auth.help.dockerDescription', {
                        command: 'docker exec -it gpt-load sh',
                      })}
                    </Text>
                  </VStack>
                </VStack>
              </Collapsible>

              <HStack align="center" wrap="wrap" gap={1}>
                <Text as="span" type="supporting" color="secondary">
                  {t('auth.recoveryPrefix')}
                </Text>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  isDisabled={controlsDisabled}
                  label={t('auth.recoveryAction')}
                  onClick={() => void login.retryFromHelp()}
                />
                <Text as="span" type="supporting" color="secondary">
                  {t('auth.recoverySuffix')}
                </Text>
              </HStack>

              <Text as="p" display="block" type="supporting" color="secondary">
                {t('auth.instance', { origin: window.location.origin })}
              </Text>
            </VStack>
          </Grid>
        </Card>
      </Center>
    </VStack>
  )
}
