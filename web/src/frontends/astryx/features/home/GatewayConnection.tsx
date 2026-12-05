import * as stylex from '@stylexjs/stylex'
import { AlertDialog, Button, CodeBlock, Selector, TextInput } from '@astryxdesign/core'
import { Check, Copy, Zap } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'

import type { HomeBaseDto } from '@shared/control/resources/home'
import { revealAccessKey } from '@shared/control/resources/access-keys'
import type { MessageId } from '@shared/i18n/message-ids'
import { registerEphemeralStateCleaner } from '@shared/controllers/ephemeral-state'
import {
  createGatewayActionsController,
  type GatewayActionTarget,
} from '@shared/controllers/gateway-actions'
import {
  ccSwitchTargets,
  clientConfiguration,
  clientFields,
  clientQuickImportURL,
  clientRequiredProtocol,
  gatewayClients,
  type CCSwitchTargetID,
  type GatewayClientID,
} from '@shared/domain/home/gateway-clients'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useAppServices } from '../../app/services'
import { useClipboardCopy } from '../../app/use-clipboard-copy'
import { useMediaQuery } from '../../app/use-media-query'
import { ChannelIcon } from '../../components/ChannelIcon'
import { ClientPicker } from './ClientPicker'
import { HomeSectionHeading } from './home-chrome'
import { styles } from './parts/gatewayConnectionStyles'
import { gatewayFeedbackMessage } from './parts/gatewayFeedbackMessage'



export function GatewayConnection({
  accessKeys,
  selectedAccessKeyID,
  clientID,
  credential,
  selfScoped = false,
  onAccessKeyChange,
  onClientChange,
}: {
  accessKeys: HomeBaseDto['access_keys']
  selectedAccessKeyID: number | null
  clientID: GatewayClientID
  credential?: string
  selfScoped?: boolean
  onAccessKeyChange(id: number): void
  onClientChange(id: GatewayClientID): void
}) {
  const { apiClient } = useAppServices()
  const t = useT()
  const { copy, reset: resetCopy, dialog: copyFallbackDialog } = useClipboardCopy()

  const [controller] = useState(() => createGatewayActionsController())
  const actions = useSyncExternalStore(
    useCallback((listener) => controller.subscribe(listener), [controller]),
    () => controller.getSnapshot(),
  )
  const actionBusy = actions.busy
  const confirmOpen = actions.confirmOpen

  const [ccSwitchTargetID, setCcSwitchTargetID] = useState<CCSwitchTargetID>('claude')
  const [ccSwitchModel, setCcSwitchModel] = useState('')
  // xstyle prop types reject media-query conditions — JS-driven swap for the
  // classic ≤560px touch-target bump on the model input shell.
  const tightViewport = useMediaQuery('(max-width: 560px)')

  const origin = useState(() => window.location.origin)[0]
  const selectedKey = accessKeys.find((accessKey) => accessKey.id === selectedAccessKeyID) ?? null
  const selectOptions = accessKeys.map((accessKey) => ({
    value: String(accessKey.id),
    label: `${accessKey.name} · ${accessKey.masked_key}`,
  }))
  const currentClient =
    gatewayClients.find((candidate) => candidate.id === clientID) ?? gatewayClients[0]!
  const currentCCSwitchTarget =
    ccSwitchTargets.find((candidate) => candidate.id === ccSwitchTargetID) ?? ccSwitchTargets[0]!
  const currentRequiredProtocol = clientRequiredProtocol(currentClient, currentCCSwitchTarget)
  const selectedKeySupportsClient = Boolean(
    !currentRequiredProtocol || selectedKey?.protocols.includes(currentRequiredProtocol),
  )
  const quickImportAvailable = Boolean(currentClient.quickImport)
  const quickImportRequiresModel = clientID === 'cc-switch' && currentCCSwitchTarget.requiresModel
  const quickImportReady =
    quickImportAvailable &&
    selectedKeySupportsClient &&
    (!quickImportRequiresModel || Boolean(ccSwitchModel.trim()))
  const maskedSnippet = selectedKey
    ? clientConfiguration(
        clientID,
        origin,
        selectedKey.masked_key,
        ccSwitchTargetID,
        ccSwitchModel,
        `GPT-Load · ${selectedKey.name}`,
      )
    : ''
  const clientFieldList =
    selectedKey && currentClient.configKind === 'fields'
      ? clientFields(clientID, origin, selectedKey.masked_key)
      : []

  const clientLabel = (id: GatewayClientID): string =>
    t(`home.ledger.connection.clients.${id}` as MessageId)
  const selectedClientKind = (id: GatewayClientID): string => {
    const kind = gatewayClients.find((candidate) => candidate.id === id)?.kind
    return kind ? t(`home.ledger.connection.clientKinds.${kind}` as MessageId) : ''
  }
  const quickImportClientLabel =
    clientID === 'cc-switch'
      ? `${clientLabel(clientID)} · ${t(`home.ledger.connection.ccSwitchTargets.${ccSwitchTargetID}` as MessageId)}`
      : clientLabel(clientID)
  const configurationLanguage =
    clientID === 'new-api'
      ? t('home.ledger.connection.connectionInfo')
      : clientID === 'cc-switch'
        ? t('home.ledger.connection.importParameters')
        : t('home.ledger.connection.configuration')
  const copyConfigurationLabel =
    clientID === 'new-api'
      ? t('home.ledger.connection.copyConnectionInfo')
      : clientID === 'cc-switch'
        ? t('home.ledger.connection.copyImportParameters')
        : t('home.ledger.connection.copyConfiguration')

  const visibleFeedback =
    actions.feedback !== null &&
    actions.feedback.accessKeyID === selectedAccessKeyID &&
    actions.feedback.clientID === clientID
      ? actions.feedback
      : null
  const feedbackMessage = gatewayFeedbackMessage(visibleFeedback, quickImportClientLabel, t)
  const copySucceeded = (target: GatewayActionTarget): boolean =>
    visibleFeedback?.target === target && visibleFeedback.kind === 'success'

  const selectedProtocols = selectedKey?.protocols

  // Controller inputs — post-commit values are what pending operations compare
  // against, the same slot the classic live props occupied.
  useEffect(() => {
    controller.setOps({
      reveal: (accessKeyID, signal) =>
        revealAccessKey(apiClient, accessKeyID, signal).then((result) => result.key),
      onInvalidate: resetCopy,
    })
  }, [controller, apiClient, resetCopy])

  useEffect(() => {
    controller.setInput({
      selectedAccessKeyID,
      selectedAccessKeyPresent: selectedKey !== null,
      clientID,
      selfScoped,
      credential,
    })
  }, [controller, selectedAccessKeyID, selectedKey, clientID, selfScoped, credential])

  // Selection vanished from the loaded key list → drop every pending sensitive
  // action and the open confirmation (classic immediate watch, mount included).
  useEffect(() => {
    if (
      selectedAccessKeyID !== null &&
      accessKeys.some((accessKey) => accessKey.id === selectedAccessKeyID)
    ) {
      return
    }
    controller.selectionLost()
  }, [controller, accessKeys, selectedAccessKeyID])

  // Key/client change: invalidate pending ops and close the confirm (the local
  // model-field reset is the render adjustment below).
  const prevSelectionRef = useRef({ key: selectedAccessKeyID, client: clientID })
  useEffect(() => {
    const previous = prevSelectionRef.current
    prevSelectionRef.current = { key: selectedAccessKeyID, client: clientID }
    if (previous.key !== selectedAccessKeyID || previous.client !== clientID) {
      controller.selectionChanged()
    }
  }, [controller, selectedAccessKeyID, clientID])

  // Render adjustments — pure local state mirroring the classic watches.
  // A key change clears the CC Switch model field.
  const [lastKeyID, setLastKeyID] = useState(selectedAccessKeyID)
  if (lastKeyID !== selectedAccessKeyID) {
    setLastKeyID(selectedAccessKeyID)
    setCcSwitchModel('')
  }
  // A protocol-set change re-picks a supported CC Switch target.
  const [lastProtocols, setLastProtocols] = useState(selectedProtocols)
  if (lastProtocols !== selectedProtocols) {
    setLastProtocols(selectedProtocols)
    const protocols = selectedProtocols ?? []
    const currentTarget = ccSwitchTargets.find((candidate) => candidate.id === ccSwitchTargetID)
    if (!currentTarget || !protocols.includes(currentTarget.requiredProtocol)) {
      const supported = ccSwitchTargets.find((candidate) =>
        protocols.includes(candidate.requiredProtocol),
      )
      if (supported) setCcSwitchTargetID(supported.id)
    }
  }

  // Any edit to the snippet inputs (target app, model, credential) invalidates
  // outstanding sensitive operations — the classic flush:sync watch.
  const prevConfigRef = useRef({ ccSwitchTargetID, ccSwitchModel, credential })
  useEffect(() => {
    const previous = prevConfigRef.current
    if (
      previous.ccSwitchTargetID === ccSwitchTargetID &&
      previous.ccSwitchModel === ccSwitchModel &&
      previous.credential === credential
    ) {
      return
    }
    prevConfigRef.current = { ccSwitchTargetID, ccSwitchModel, credential }
    controller.invalidate()
  }, [controller, ccSwitchTargetID, ccSwitchModel, credential])

  useEffect(() => {
    const unregister = registerEphemeralStateCleaner(() => controller.invalidate())
    return () => {
      unregister()
      controller.dispose()
    }
  }, [controller])

  function selectKey(value: string): void {
    if (actionBusy) return
    const id = Number(value)
    if (Number.isSafeInteger(id) && accessKeys.some((accessKey) => accessKey.id === id)) {
      onAccessKeyChange(id)
    }
  }

  function selectCCSwitchTarget(value: CCSwitchTargetID): void {
    if (actionBusy) return
    const target = ccSwitchTargets.find((candidate) => candidate.id === value)
    if (!target || !selectedKey?.protocols.includes(target.requiredProtocol)) return
    controller.invalidate()
    controller.setConfirmOpen(false)
    setCcSwitchTargetID(target.id)
    // Switching the target app keeps the model text — it usually carries over
    // to the other app and clearing it would force a retype.
  }

  async function copyAccessKey(): Promise<void> {
    await controller.withRevealedKey('key', async (key, isCurrent) => {
      if (!isCurrent()) return
      return copy(key)
    })
  }

  async function copyClientConfiguration(): Promise<void> {
    if (!selectedKeySupportsClient) return

    if (clientID === 'codex') {
      try {
        const result = await copy(maskedSnippet)
        if (result === 'success') controller.reportImmediate('configuration', 'success')
      } catch {
        controller.reportImmediate('configuration', 'failure')
      }
      return
    }

    await controller.withRevealedKey('configuration', async (key, isCurrent) => {
      if (!isCurrent()) return
      let configuration: string | undefined
      try {
        configuration = clientConfiguration(
          clientID,
          origin,
          key,
          ccSwitchTargetID,
          ccSwitchModel,
          `GPT-Load · ${selectedKey?.name ?? ''}`,
        )
        if (!isCurrent()) return
        return await copy(configuration)
      } finally {
        configuration = undefined
      }
    })
  }

  async function copyField(field: { id: 'baseUrl' | 'apiKey'; secret?: boolean }): Promise<void> {
    if (!selectedKeySupportsClient) return
    if (!field.secret) {
      // Non-secret fields copy their displayed value directly — no reveal.
      const entry = clientFieldList.find((candidate) => candidate.id === field.id)
      if (!entry) return
      try {
        const result = await copy(entry.value)
        if (result === 'success') controller.reportImmediate(field.id, 'success')
      } catch {
        controller.reportImmediate(field.id, 'failure')
      }
      return
    }
    await controller.withRevealedKey(field.id, async (key, isCurrent) => {
      if (!isCurrent()) return
      return copy(key)
    })
  }

  async function openQuickImport(): Promise<void> {
    if (!quickImportReady || actionBusy) return

    const popup = window.open('about:blank', '_blank')
    if (!popup) {
      controller.reportImmediate('quick-import', 'popup-blocked')
      return
    }
    try {
      popup.opener = null
    } catch {
      popup.close()
      controller.reportImmediate('quick-import', 'failure')
      return
    }
    controller.setConfirmOpen(false)

    let target: string | undefined
    const opened = await controller.withRevealedKey('quick-import', (key, isCurrent) => {
      if (!isCurrent()) return
      target =
        clientQuickImportURL(
          clientID,
          origin,
          key,
          ccSwitchTargetID,
          ccSwitchModel,
          `GPT-Load · ${selectedKey?.name ?? ''}`,
        ) ?? undefined
      if (!target) throw new Error('QUICK_IMPORT_UNAVAILABLE')
      if (!isCurrent()) return
      popup.location.replace(target)
    })
    target = undefined
    if (!opened) popup.close()
  }

  return (
    <section aria-labelledby="gateway-connection-title">
      <HomeSectionHeading id="gateway-connection-title" title={t('home.ledger.connection.title')} />

      {selectedKey === null ? (
        <div {...stylex.props(styles.empty)}>
          <p {...stylex.props(styles.emptyText)}>{t('home.ledger.connection.noAccessKey')}</p>
          {!selfScoped && (
            <RouteLink
              to={`${pagePath('settings')}?section=credentials`}
              {...stylex.props(styles.createLink)}
            >
              {t('home.ledger.connection.createAccessKey')}
            </RouteLink>
          )}
        </div>
      ) : (
        <>
          <div {...stylex.props(styles.toolbar)}>
            <div {...stylex.props(styles.keyField)}>
              <label {...stylex.props(styles.label)} htmlFor="gateway-access-key">
                {t('home.ledger.connection.accessKey')}
              </label>
              <div {...stylex.props(styles.keyControl)}>
                <Selector
                  id="gateway-access-key"
                  variant="ghost"
                  size="sm"
                  controlXstyle={styles.keySelector}
                  label={t('home.ledger.connection.accessKey')}
                  isLabelHidden
                  value={String(selectedKey.id)}
                  options={selectOptions}
                  isDisabled={actionBusy || selfScoped}
                  onChange={selectKey}
                />
                <span {...stylex.props(styles.keyCopy)}>
                  <Button
                    variant="ghost"
                    size="sm"
                    isIconOnly
                    label={t('home.ledger.connection.copyAccessKey')}
                    icon={
                      copySucceeded('key') ? (
                        <Check size={16} aria-hidden="true" />
                      ) : (
                        <Copy size={16} aria-hidden="true" />
                      )
                    }
                    isLoading={actionBusy}
                    isDisabled={actionBusy}
                    onClick={() => void copyAccessKey()}
                  />
                </span>
              </div>
            </div>

            <div {...stylex.props(styles.clients)}>
              <span id="gateway-client-label" {...stylex.props(styles.label)}>
                {t('home.ledger.connection.clients.label')}
              </span>
              <ClientPicker
                value={clientID}
                protocols={selectedKey.protocols}
                disabled={actionBusy}
                onChange={onClientChange}
              />
            </div>
          </div>

          <div {...stylex.props(styles.panel)}>
            <header {...stylex.props(styles.panelHeader)}>
              <span {...stylex.props(styles.panelTitle)}>
                <strong {...stylex.props(styles.panelTitleStrong)}>{clientLabel(clientID)}</strong>
                <span {...stylex.props(styles.panelTitleKind)}>{selectedClientKind(clientID)}</span>
              </span>
              {quickImportAvailable && (
                <Button
                  size="sm"
                  icon={<Zap size={14} aria-hidden="true" />}
                  isDisabled={!quickImportReady || actionBusy}
                  isLoading={actionBusy}
                  label={t(
                    clientID === 'cc-switch'
                      ? 'home.ledger.connection.importAndEnable'
                      : 'home.ledger.connection.quickImport',
                  )}
                  onClick={() => controller.setConfirmOpen(true)}
                />
              )}
            </header>

            <div {...stylex.props(styles.panelBody)}>
              {clientID === 'cc-switch' && (
                <div {...stylex.props(styles.ccSwitchOptions)}>
                  <div {...stylex.props(styles.ccSwitchTarget)}>
                    <span {...stylex.props(styles.label)}>
                      {t('home.ledger.connection.targetApplication')}
                    </span>
                    <div
                      {...stylex.props(styles.targets)}
                      role="group"
                      aria-label={t('home.ledger.connection.targetApplication')}
                    >
                      {ccSwitchTargets.map((target) => (
                        <button
                          key={target.id}
                          {...stylex.props(
                            styles.target,
                            target.id === ccSwitchTargetID && styles.targetSelected,
                          )}
                          type="button"
                          disabled={
                            actionBusy || !selectedKey.protocols.includes(target.requiredProtocol)
                          }
                          aria-pressed={target.id === ccSwitchTargetID}
                          onClick={() => selectCCSwitchTarget(target.id)}
                        >
                          <span {...stylex.props(styles.targetIcon)}>
                            <ChannelIcon icon={target.icon} mark={target.mark} />
                          </span>
                          <span>
                            {t(`home.ledger.connection.ccSwitchTargets.${target.id}` as MessageId)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div {...stylex.props(styles.ccSwitchModel)}>
                    <span {...stylex.props(styles.label)}>
                      {t('home.ledger.connection.primaryModel')}
                      {quickImportRequiresModel && ` · ${t('home.ledger.connection.required')}`}
                    </span>
                    <TextInput
                      id="cc-switch-primary-model"
                      label={t('home.ledger.connection.primaryModel')}
                      isLabelHidden
                      placeholder={t('home.ledger.connection.modelPlaceholder')}
                      value={ccSwitchModel}
                      onChange={setCcSwitchModel}
                      isDisabled={actionBusy}
                      {...({ maxLength: 200, spellCheck: false } as const)}
                      size="sm"
                      controlXstyle={[styles.modelInput, tightViewport && styles.modelInputTight]}
                    />
                  </div>
                </div>
              )}

              {!selectedKeySupportsClient && (
                <p {...stylex.props(styles.hint, styles.hintWarning)} role="status">
                  <span {...stylex.props(styles.hintGlyph)} aria-hidden="true">
                    ▲
                  </span>
                  {t('home.ledger.connection.protocolUnavailable', {
                    client: quickImportClientLabel,
                    protocol: currentRequiredProtocol ?? '',
                  })}
                </p>
              )}

              {quickImportRequiresModel && !ccSwitchModel.trim() && (
                <p {...stylex.props(styles.hint, styles.hintWarning)} role="status">
                  <span {...stylex.props(styles.hintGlyph)} aria-hidden="true">
                    ▲
                  </span>
                  {t('home.ledger.connection.ccSwitchModelRequired')}
                </p>
              )}

              <div {...stylex.props(styles.guide)}>
                {currentClient.configKind === 'snippet' ? (
                  <div {...stylex.props(styles.guideColumn)}>
                    <p {...stylex.props(styles.guideCaption)}>
                      <span>{configurationLanguage}</span>
                      <Button
                        variant="ghost"
                        size="sm"
                        isIconOnly
                        label={copyConfigurationLabel}
                        icon={
                          copySucceeded('configuration') ? (
                            <Check size={16} aria-hidden="true" />
                          ) : (
                            <Copy size={16} aria-hidden="true" />
                          )
                        }
                        isLoading={actionBusy}
                        isDisabled={
                          !selectedKeySupportsClient ||
                          actionBusy ||
                          (quickImportRequiresModel && !ccSwitchModel.trim())
                        }
                        onClick={() => void copyClientConfiguration()}
                      />
                    </p>
                    <CodeBlock
                      code={maskedSnippet}
                      language="json"
                      title={configurationLanguage}
                      hasLanguageLabel={false}
                      container="section"
                      width="100%"
                      isWrapped
                      xstyle={styles.guideCode}
                    />
                  </div>
                ) : (
                  <section {...stylex.props(styles.guideColumn)}>
                    <p {...stylex.props(styles.guideCaption)}>
                      {t('home.ledger.connection.fieldsTitle')}
                    </p>
                    <dl {...stylex.props(styles.fields)}>
                      {clientFieldList.map((field) => (
                        <div key={field.id} {...stylex.props(styles.fieldRow)}>
                          <dt {...stylex.props(styles.fieldTerm)}>
                            {t(`home.ledger.connection.fields.${field.id}` as MessageId)}
                          </dt>
                          <dd {...stylex.props(styles.fieldValue)}>
                            <code {...stylex.props(styles.fieldCode)}>{field.value}</code>
                            <Button
                              variant="ghost"
                              size="sm"
                              isIconOnly
                              label={t('home.ledger.connection.copyField', {
                                field: t(`home.ledger.connection.fields.${field.id}` as MessageId),
                              })}
                              icon={
                                copySucceeded(field.id) ? (
                                  <Check size={16} aria-hidden="true" />
                                ) : (
                                  <Copy size={16} aria-hidden="true" />
                                )
                              }
                              isLoading={field.secret ? actionBusy : false}
                              isDisabled={!selectedKeySupportsClient || actionBusy}
                              onClick={() => void copyField(field)}
                            />
                          </dd>
                        </div>
                      ))}
                    </dl>
                  </section>
                )}

                <section {...stylex.props(styles.guideColumn)}>
                  <p {...stylex.props(styles.guideCaption)}>
                    {t('home.ledger.connection.stepsTitle')}
                  </p>
                  <ol {...stylex.props(styles.steps)}>
                    {Array.from({ length: currentClient.steps }, (_, index) => index + 1).map(
                      (step) => (
                        <li key={step} {...stylex.props(styles.step)}>
                          <span {...stylex.props(styles.stepNumber)} aria-hidden="true">
                            {String(step).padStart(2, '0')}
                          </span>
                          <p {...stylex.props(styles.stepText)}>
                            {t(`home.ledger.connection.steps.${clientID}.s${step}` as MessageId)}
                          </p>
                        </li>
                      ),
                    )}
                  </ol>
                </section>
              </div>
            </div>
          </div>
        </>
      )}

      {visibleFeedback !== null && (
        <p {...stylex.props(styles.feedback)} role="status">
          {feedbackMessage}
        </p>
      )}

      {copyFallbackDialog}

      <AlertDialog
        isOpen={confirmOpen}
        onOpenChange={(open) => {
          if (!open) controller.setConfirmOpen(false)
        }}
        title={t('home.ledger.connection.quickImportConfirmTitle', {
          client: quickImportClientLabel,
        })}
        description={t('home.ledger.connection.quickImportConfirmDescription', {
          client: quickImportClientLabel,
        })}
        cancelLabel={t('common.cancel')}
        actionLabel={t(
          clientID === 'cc-switch'
            ? 'home.ledger.connection.importAndEnable'
            : 'home.ledger.connection.openAndImport',
        )}
        actionVariant="primary"
        isActionLoading={actionBusy}
        onAction={() => void openQuickImport()}
      />
    </section>
  )
}
