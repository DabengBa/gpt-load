import { Button, Skeleton, Icon, Heading, VStack } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { TriangleAlert } from 'lucide-react'
import { SectionNav } from '../../components/SectionNav'
import { ContentPanel } from '../../components/ContentPanel'
import { CredentialsSection } from './CredentialsSection'
import { SystemInfoSection } from './SystemInfoSection'
import { SettingsSaveControls } from './SettingsSaveControls'
import { SettingsEditors } from './SettingsEditors'
import { useSettingsController } from './use-settings-controller'
import { focusInvalidSetting, settingLabel } from './settings-validation'
import { styles } from './parts/settingsViewStyles'

export function SettingsView() {
  const state = useSettingsController()
  return <SettingsViewSurface state={state} />
}

function SettingsViewSurface({ state }: { state: ReturnType<typeof useSettingsController> }) {
  const {
    t,
    settingsQuery,
    resource,
    initialLoading,
    settingsRefreshing,
    controller,
    base,
    draft,
    pending,
    failed,
    operationLocked,
    dirty,
    valid,
    ready,
    savedFeedback,
    savedAtLabel,
    saveBarError,
    changedLabels,
    invalidKeys,
    unsaved,
    navItems,
    activeSection,
    navigateSection,
    selectSection,
    proxyMode,
    proxyEndpoint,
    setProxyMode,
    setProxyEndpoint,
    browserAccessEditorRevision,

    setHeaderRulesRawValid,
    setResponseRulesValid,
    setHeaderRulesInvalidEdits,
    setResponseRulesInvalidEdits,
    discardDialogOpen,
    setDiscardDialogOpen,
    requestDiscard,
    confirmDiscard,
    handleSaveAll,
  } = state
  return (
    <div {...stylex.props(styles.page)}>
      <div {...stylex.props(styles.pageInner)}>
        <article {...stylex.props(styles.sheet)} aria-labelledby="settings-title">
          <Heading level={1} id="settings-title" data-shell-page-title xstyle={styles.title}>
            {t('settings.title')}
          </Heading>
          <span aria-live="polite" {...stylex.props(styles.refreshing)}>
            {settingsRefreshing ? t('settings.loading') : ''}
          </span>
          <div {...stylex.props(styles.layout)}>
            <SectionNav
              value={activeSection}
              items={navItems}
              label={t('settings.navigation.label')}

              appearance="ledger"
              onNavigate={selectSection}
              onSelect={navigateSection}
            />

            <div {...stylex.props(styles.content)}>
              {(settingsQuery.isPending && resource === null) || initialLoading ? (
                <div
                  {...stylex.props(styles.skeleton, styles.fullWidth)}
                  role="status"
                  aria-label={t('settings.loading')}
                >
                  {Array.from({ length: 6 }, (_, index) => (
                    <Skeleton key={index} height={120} radius={2} />
                  ))}
                </div>
              ) : settingsQuery.isError && resource === null ? (
                <div {...stylex.props(styles.errorBox, styles.fullWidth)} role="alert">
                  <Icon icon={TriangleAlert} size="sm" />
                  <span>{t('settings.loadFailed')}</span>
                  <Button
                    variant="secondary"
                    size="sm"
                    label={t('common.retry')}
                    onClick={() => void settingsQuery.refetch()}
                  />
                </div>
              ) : base !== null && draft !== null ? (
                <>
                  {settingsQuery.isError && (
                    <div {...stylex.props(styles.staleBanner, styles.fullWidth)} role="status">
                      <Icon icon={TriangleAlert} size="xsm" />
                      <span>{t('settings.stale')}</span>
                      <Button
                        variant="secondary"
                        size="sm"
                        label={t('common.retry')}
                        onClick={() => void settingsQuery.refetch()}
                      />
                    </div>
                  )}

                  <SettingsValidation
                    invalidKeys={invalidKeys}
                    t={t}
                    navigateSection={navigateSection}
                  />

                  <SettingsEditors
                    base={base}
                    draft={draft}
                    disabled={operationLocked}
                    publish={(key, next) => controller.updateDraft({ key, draft: next })}
                    proxyMode={proxyMode}
                    proxyEndpoint={proxyEndpoint}
                    setProxyMode={setProxyMode}
                    setProxyEndpoint={setProxyEndpoint}
                    browserAccessEditorRevision={browserAccessEditorRevision}

                    setHeaderRulesRawValid={setHeaderRulesRawValid}
                    setResponseRulesValid={setResponseRulesValid}
                    setHeaderRulesInvalidEdits={setHeaderRulesInvalidEdits}
                    setResponseRulesInvalidEdits={setResponseRulesInvalidEdits}
                  />
                </>
              ) : null}

              <div {...stylex.props(styles.contentSection, styles.fullWidth)}>
                <CredentialsSection />
              </div>
              <div {...stylex.props(styles.contentSection, styles.fullWidth)}>
                <ContentPanel>
                  <SystemInfoSection />
                </ContentPanel>
              </div>
            </div>
          </div>
          <SettingsSaveControls
            discardDialogOpen={discardDialogOpen}
            setDiscardDialogOpen={setDiscardDialogOpen}
            changedLabels={changedLabels}
            confirmDiscard={confirmDiscard}
            ready={ready}
            dirty={dirty}
            pending={pending}
            failed={failed}
            saved={savedFeedback}
            saveBarError={saveBarError}
            savedAtLabel={savedAtLabel}
            operationLocked={operationLocked}
            valid={valid}
            requestDiscard={requestDiscard}
            handleSaveAll={handleSaveAll}
          />
        </article>
      </div>
      {unsaved.dialog}
    </div>
  )
}

function SettingsValidation({
  invalidKeys,
  t,
  navigateSection,
}: Pick<ReturnType<typeof useSettingsController>, 'invalidKeys' | 't' | 'navigateSection'>) {
  return (
    <>
      {invalidKeys.length > 0 && (
        <section {...stylex.props(styles.validation, styles.fullWidth)} role="alert" tabIndex={-1}>
          <strong {...stylex.props(styles.validationTitle)}>
            {t('settings.validation.title')}
          </strong>
          <VStack as="ul" xstyle={styles.validationList}>
            {invalidKeys.map((key) => (
              <VStack as="li" key={key}>
                <Button
                  variant="ghost"
                  size="sm"
                  xstyle={styles.validationLink}
                  label={settingLabel(key, t)}
                  onClick={() => focusInvalidSetting(key, navigateSection)}
                />
              </VStack>
            ))}
          </VStack>
        </section>
      )}
    </>
  )
}
