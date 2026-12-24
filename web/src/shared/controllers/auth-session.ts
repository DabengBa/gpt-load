import type { QueryClient } from '@tanstack/query-core'

import {
  ApiError,
  InvalidResponseError,
  NetworkError,
  RequestCancelledError,
} from '@shared/http/errors'
import type { AuthPrincipalType, AuthSessionPayload } from '@shared/http/types'
import { controlQueryKeys } from '@shared/control/query-keys'

export const authSessionQueryKey = ['auth', 'session'] as const
const authStorageKey = 'gpt-load.auth-key'

type AuthPhase =
  | 'anonymous'
  | 'unvalidated'
  | 'validating'
  | 'validated'
  | 'locked'
  | 'network-error'
  | 'invalid-response'

interface AuthState {
  phase: AuthPhase
  retryAfterSeconds: number
  principalType: AuthPrincipalType | null
}

export interface AuthSession {
  getState: () => AuthState
  subscribe: (listener: () => void) => () => void
  getAuthKey: () => string
  getPrincipalType: () => AuthPrincipalType | null
  hasCredential: () => boolean
  ensureValidated: () => Promise<void>
  login: (candidate: string) => Promise<void>
  retryValidation: () => Promise<void>
  clear: () => void
}

export interface AuthSessionDependencies {
  storage?: Storage
  queryClient: QueryClient
  onClear?: () => void
  validate: (
    key: string,
    globalUnauthorized: boolean,
    signal?: AbortSignal,
  ) => Promise<AuthSessionPayload>
}

function readStoredCredential(storage?: Storage): string {
  try {
    return storage?.getItem(authStorageKey) || ''
  } catch {
    return ''
  }
}

function writeStoredCredential(storage: Storage | undefined, credential: string): void {
  try {
    storage?.setItem(authStorageKey, credential)
  } catch {
    // The in-memory credential remains usable when browser storage is unavailable.
  }
}

function removeStoredCredential(storage?: Storage): void {
  try {
    storage?.removeItem(authStorageKey)
  } catch {
    // Clearing the in-memory credential remains authoritative.
  }
}

export function clearAuthenticatedClientState(queryClient: QueryClient): Promise<void> {
  const cancellation = queryClient.cancelQueries({ queryKey: controlQueryKeys.all })
  queryClient.removeQueries({ queryKey: controlQueryKeys.all })
  queryClient.removeQueries({ queryKey: authSessionQueryKey })
  queryClient.getMutationCache().clear()
  return cancellation
}

function createAuthSessionCore(deps: AuthSessionDependencies) {
  let credential = readStoredCredential(deps.storage)
  let credentialRevision = 0
  let state: AuthState = {
    phase: credential ? 'unvalidated' : 'anonymous',
    retryAfterSeconds: 0,
    principalType: null,
  }
  const listeners = new Set<() => void>()
  let validationPromise: Promise<void> | undefined

  function setState(patch: Partial<AuthState>): void {
    state = { ...state, ...patch }
    for (const listener of listeners) listener()
  }

  function clear(): void {
    credential = ''
    credentialRevision += 1
    removeStoredCredential(deps.storage)
    setState({ phase: 'anonymous', retryAfterSeconds: 0, principalType: null })
    deps.onClear?.()
    void clearAuthenticatedClientState(deps.queryClient)
  }

  function applyValidationError(error: unknown): void {
    if (error instanceof ApiError && error.code === 'UNAUTHORIZED') {
      clear()
      return
    }
    if (error instanceof ApiError && error.code === 'AUTH_LOCKED') {
      setState({
        phase: 'locked',
        retryAfterSeconds: Math.max(1, Math.ceil(error.retryAfterSeconds ?? 1)),
      })
      return
    }
    if (error instanceof NetworkError) {
      setState({ phase: 'network-error', retryAfterSeconds: 0 })
      return
    }
    if (error instanceof RequestCancelledError) {
      setState({ phase: 'unvalidated', retryAfterSeconds: 0 })
      return
    }
    if (error instanceof InvalidResponseError) {
      setState({ phase: 'invalid-response', retryAfterSeconds: 0 })
    }
  }

  return {
    getCredential: () => credential,
    setCredential(value: string): void {
      credential = value
    },
    getCredentialRevision: () => credentialRevision,
    bumpCredentialRevision(): void {
      credentialRevision += 1
    },
    getState: () => state,
    setState,
    applyValidationError,
    clear,
    subscribe(listener: () => void): () => void {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    getValidationPromise: () => validationPromise,
    setValidationPromise(promise: Promise<void> | undefined): void {
      validationPromise = promise
    },
  }
}

interface AuthValidationContext {
  key: string
  revision: number
  deps: AuthSessionDependencies
  core: ReturnType<typeof createAuthSessionCore>
  applyValidationError: (error: unknown) => void
}

function runAuthValidation(context: AuthValidationContext): Promise<void> {
  const { key, revision, deps, core } = context
  core.setState({ phase: 'validating', retryAfterSeconds: 0 })
  const pending = deps.queryClient
    .fetchQuery({
      queryKey: authSessionQueryKey,
      queryFn: ({ signal }) => deps.validate(key, true, signal),
      staleTime: Infinity,
      retry: false,
    })
    .then((payload) => {
      if (!isValidAuthSessionPayload(payload)) {
        throw new InvalidResponseError()
      }
      if (revision === core.getCredentialRevision() && key === core.getCredential()) {
        core.setState({
          phase: 'validated',
          retryAfterSeconds: 0,
          principalType: payload.principal_type,
        })
      }
    })
    .catch((error: unknown) => {
      if (revision !== core.getCredentialRevision() || key !== core.getCredential()) {
        return
      }
      context.applyValidationError(error)
      throw error
    })
  const shared = pending.finally(() => {
    if (core.getValidationPromise() === shared) {
      core.setValidationPromise(undefined)
    }
  })
  core.setValidationPromise(shared)
  return shared
}

export function createAuthSession(deps: AuthSessionDependencies): AuthSession {
  const core = createAuthSessionCore(deps)

  function ensureValidated(): Promise<void> {
    const key = core.getCredential()
    if (!key) {
      return Promise.reject(new ApiError(401, 'UNAUTHORIZED', 'UNAUTHORIZED'))
    }
    if (core.getState().phase === 'validated') {
      return Promise.resolve()
    }
    const activePromise = core.getValidationPromise()
    if (activePromise) return activePromise

    return runAuthValidation({
      key,
      revision: core.getCredentialRevision(),
      deps,
      core,
      applyValidationError: core.applyValidationError,
    })
  }

  function retryValidation(): Promise<void> {
    deps.queryClient.removeQueries({ queryKey: authSessionQueryKey })
    if (core.getCredential()) {
      core.setState({ phase: 'unvalidated' })
    }
    return ensureValidated()
  }

  async function login(candidate: string): Promise<void> {
    const payload = await deps.validate(candidate, false)
    if (!isValidAuthSessionPayload(payload)) {
      throw new InvalidResponseError()
    }

    await clearAuthenticatedClientState(deps.queryClient)
    core.bumpCredentialRevision()
    core.setCredential(candidate)
    writeStoredCredential(deps.storage, candidate)
    core.setState({
      phase: 'validated',
      retryAfterSeconds: 0,
      principalType: payload.principal_type,
    })
    deps.queryClient.setQueryData(authSessionQueryKey, payload)
  }

  return {
    getState: core.getState,
    subscribe: (listener) => core.subscribe(listener),
    getAuthKey: core.getCredential,
    getPrincipalType: () => core.getState().principalType,
    hasCredential: () => core.getCredential().length > 0,
    ensureValidated,
    login,
    retryValidation,
    clear: core.clear,
  }
}

function isValidAuthSessionPayload(payload: AuthSessionPayload | undefined): boolean {
  return (
    payload?.authenticated === true &&
    (payload.principal_type === 'admin' || payload.principal_type === 'access_key')
  )
}
