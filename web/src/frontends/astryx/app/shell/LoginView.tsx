import { Text } from '@astryxdesign/core'
import { VStack } from '@astryxdesign/core/VStack'
import { Heading } from '@astryxdesign/core/Heading'
import { Icon } from '@astryxdesign/core/Icon'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Collapsible } from '@astryxdesign/core/Collapsible'

import { IconButton } from '@astryxdesign/core/IconButton'
import { InputGroup } from '@astryxdesign/core/InputGroup'
import { TextInput } from '@astryxdesign/core/TextInput'
import * as stylex from '@stylexjs/stylex'
import { useRouter, useSearch } from '@tanstack/react-router'
import { Eye, EyeOff } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'

import { ApiError, NetworkError } from '@shared/http/errors'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../i18n'
import { useAppServices } from '../services'
import { safeRedirect } from '../safe-redirect'
import { useCountdown } from './use-countdown'

type Feedback = 'invalid' | 'locked' | 'network' | 'invalid-response'

const compact = '@media (max-width: 860px)'
const collapse = '@media (max-width: 900px)'

const styles = stylex.create({
  frame: {
    display: 'grid',
    minHeight: 'calc(100vh - var(--topbar-height))',
    placeItems: 'center',
    padding: {
      default: 'var(--stage-padding-top) var(--stage-padding-inline) var(--stage-padding-bottom)',
      [compact]:
        'var(--stage-padding-top-compact) var(--stage-padding-inline-compact) var(--stage-padding-bottom-compact)',
    },
  },
  sheet: {
    display: 'grid',
    width: 'min(100%, var(--page-max))',
    minHeight: '500px',
    gridTemplateColumns: { default: 'minmax(0, 1fr) 420px', [collapse]: '1fr' },
    overflow: 'hidden',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-page, 10px)',
    backgroundColor: 'var(--color-surface)',
  },
  intro: {
    display: { default: 'flex', [collapse]: 'none' },
    minWidth: 0,
    flexDirection: 'column',
    justifyContent: 'center',
    borderRightWidth: '1px',
    borderRightStyle: 'solid',
    borderRightColor: 'var(--color-border-subtle)',
    padding: '50px 56px 44px',
  },

  headline: {
    margin: 0,
    maxWidth: '20ch',
    fontFamily: 'var(--font-serif)',
    fontSize: 'var(--text-display-2-size)',
    fontWeight: 500,
    letterSpacing: '-0.03em',
    lineHeight: 1.15,
  },
  lead: {
    margin: '14px 0 0',
    maxWidth: '52ch',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-body-size)',
    lineHeight: 'var(--line-editorial)',
  },
  capabilities: {
    display: 'grid',
    gap: '18px',
    margin: '34px 0 0',
    padding: 0,
    listStyle: 'none',
  },
  capability: {
    display: 'flex',
    flexDirection: 'row',
    gap: '12px',
    alignItems: 'baseline',
  },
  capabilityIndex: {
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
  },
  capabilityTitle: {
    fontSize: 'var(--text-body-size)',
    fontWeight: 560,
  },
  capabilityDescription: {
    margin: '2px 0 0',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  auth: {
    display: 'flex',
    alignItems: 'center',
    padding: '40px 34px',
  },
  authInner: {
    width: '100%',
  },
  authTitle: {
    margin: 0,
    fontSize: 'var(--text-heading-3-size)',
    fontWeight: 600,
    letterSpacing: '-0.01em',
  },
  authDescription: {
    margin: '6px 0 0',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  form: {
    display: 'grid',
    gap: '14px',
    marginTop: '22px',
  },
  inputGroup: {
    width: '100%',
    boxSizing: 'border-box',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: {
      default: 'var(--color-border-emphasized)',
      ':focus-within': 'var(--color-accent)',
    },
    borderRadius: 'var(--radius-element)',
    backgroundColor: 'var(--color-background-surface)',
    height: { default: '34px', '@media (max-width: 860px)': '44px' },
  },
  groupedInput: {
    borderWidth: 0,
    boxShadow: {
      default: 'none',
      ':focus-within': 'none',
      '@media (hover: hover)': { default: null, ':hover': 'none' },
    },
  },
  reveal: {
    alignSelf: 'center',
    flexShrink: 0,
    marginRight: '2px',
  },
  sessionNote: {
    margin: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  code: {
    fontFamily: 'var(--font-mono)',
  },
  help: {
    marginTop: '4px',
  },
  helpSources: {
    display: 'grid',
    gap: '12px',
    paddingTop: '10px',
  },
  helpSourceTitle: {
    fontSize: 'var(--text-meta)',
    fontWeight: 560,
  },
  helpSourceBody: {
    margin: '2px 0 0',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  recovery: {
    margin: '4px 0 0',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  recoveryAction: {
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'var(--color-action)',
    padding: 0,
    fontFamily: 'inherit',
    fontSize: 'inherit',
    fontWeight: 'inherit',
    lineHeight: 'inherit',
    letterSpacing: 'inherit',
    cursor: 'pointer',
    textDecoration: 'underline',
  },
  instance: {
    margin: '18px 0 0',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
})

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
  return (
    <VStack as="main" xstyle={styles.frame} aria-labelledby="login-intro-title">
      <Text as="div" type="inherit" display="block" xstyle={styles.sheet}>
        <section {...stylex.props(styles.intro)} aria-labelledby="login-intro-title">
          <Heading level={1} id="login-intro-title" xstyle={styles.headline}>
            {t('auth.headline')}
          </Heading>
          <Text as="p" display="block" xstyle={styles.lead}>
            {t('auth.lead')}
          </Text>

          <VStack as="ol" xstyle={styles.capabilities}>
            {([1, 2, 3] as const).map((number) => (
              <VStack as="li" key={number} xstyle={styles.capability}>
                <Text as="span" type="inherit" aria-hidden xstyle={styles.capabilityIndex}>
                  {String(number).padStart(2, '0')}
                </Text>
                <Text as="div" type="inherit" display="block">
                  <strong {...stylex.props(styles.capabilityTitle)}>
                    {t(`auth.capabilities.${number}.title`)}
                  </strong>
                  <Text as="p" display="block" xstyle={styles.capabilityDescription}>
                    {t(`auth.capabilities.${number}.description`)}
                  </Text>
                </Text>
              </VStack>
            ))}
          </VStack>
        </section>

        <section {...stylex.props(styles.auth)} aria-labelledby="login-title">
          <Text as="div" type="inherit" display="block" xstyle={styles.authInner}>
            <Heading level={2} id="login-title" xstyle={styles.authTitle}>
              {t('auth.loginTitle')}
            </Heading>
            <Text as="p" display="block" xstyle={styles.authDescription}>
              {t('auth.loginDescription')}
            </Text>

            <form {...stylex.props(styles.form)} noValidate onSubmit={login.onSubmit}>
              <InputGroup
                label={t('auth.keyLabel')}
                isDisabled={controlsDisabled}
                xstyle={styles.inputGroup}
              >
                <TextInput
                  label=""
                  controlXstyle={styles.groupedInput}
                  htmlName="auth-key"
                  type={visible ? 'text' : 'password'}
                  autoComplete="current-password"
                  hasAutoFocus
                  placeholder={t('auth.keyPlaceholder')}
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
                  xstyle={styles.reveal}
                  label={visible ? t('auth.conceal') : t('auth.reveal')}
                  icon={visible ? <Icon icon={EyeOff} size="sm" /> : <Icon icon={Eye} size="sm" />}
                  variant="ghost"
                  size="sm"
                  isDisabled={controlsDisabled}
                  onClick={() => login.setVisible((current) => !current)}
                />
              </InputGroup>

              {feedbackMessage !== '' && (
                <Text as="div" type="inherit" display="block" id="auth-feedback">
                  <Banner status={feedbackTone} title={feedbackMessage} />
                </Text>
              )}

              <Button
                type="submit"
                variant="primary"
                label={submitting ? t('auth.submitting') : t('auth.submit')}
                isLoading={submitting}
                isDisabled={controlsDisabled}
              />

              <Text as="p" display="block" xstyle={styles.sessionNote}>
                {t('auth.sessionNotePrefix')}
                <code {...stylex.props(styles.code)}>localStorage</code>
                {t('auth.sessionNoteSuffix')}
              </Text>
            </form>

            <Text as="div" type="inherit" display="block" xstyle={styles.help}>
              <Collapsible
                trigger={t('auth.help.title')}
                isOpen={login.helpOpen}
                onOpenChange={login.setHelpOpen}
              >
                <Text as="div" type="inherit" display="block" xstyle={styles.helpSources}>
                  <Text as="div" type="inherit" display="block">
                    <strong {...stylex.props(styles.helpSourceTitle)}>
                      {t('auth.help.accessKeyTitle')}
                    </strong>
                    <Text as="p" display="block" xstyle={styles.helpSourceBody}>
                      {t('auth.help.accessKeyDescription')}
                    </Text>
                  </Text>
                  <Text as="div" type="inherit" display="block">
                    <strong {...stylex.props(styles.helpSourceTitle)}>
                      {t('auth.help.environmentTitle')}
                    </strong>
                    <Text as="p" display="block" xstyle={styles.helpSourceBody}>
                      {t('auth.help.environmentDescription', { key: 'AUTH_KEY' })}
                    </Text>
                  </Text>
                  <Text as="div" type="inherit" display="block">
                    <strong {...stylex.props(styles.helpSourceTitle)}>
                      {t('auth.help.fileTitle')}
                    </strong>
                    <Text as="p" display="block" xstyle={styles.helpSourceBody}>
                      {t('auth.help.fileDescription', {
                        path: '${DATA_DIR}/auth.key',
                        containerPath: '/app/data/auth.key',
                      })}
                    </Text>
                  </Text>
                  <Text as="div" type="inherit" display="block">
                    <strong {...stylex.props(styles.helpSourceTitle)}>
                      {t('auth.help.dockerTitle')}
                    </strong>
                    <Text as="p" display="block" xstyle={styles.helpSourceBody}>
                      {t('auth.help.dockerDescription', {
                        command: 'docker exec -it gpt-load sh',
                      })}
                    </Text>
                  </Text>
                </Text>
              </Collapsible>
            </Text>

            <Text as="p" display="block" xstyle={styles.recovery}>
              {t('auth.recoveryPrefix')}{' '}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                xstyle={styles.recoveryAction}
                isDisabled={controlsDisabled}
                label={t('auth.recoveryAction')}
                onClick={() => void login.retryFromHelp()}
              />{' '}
              {t('auth.recoverySuffix')}
            </Text>

            <Text as="p" display="block" xstyle={styles.instance}>
              {t('auth.instance', { origin: window.location.origin })}
            </Text>
          </Text>
        </section>
      </Text>
    </VStack>
  )
}
