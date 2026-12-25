import {
  Banner,
  Button,
  Heading,
  Layout,
  LayoutContent,
  LayoutFooter,
  Skeleton,
  Stack,
  StackItem,
  VisuallyHidden,
  VStack,
} from '@astryxdesign/core'
import { SectionNav } from '../../components/SectionNav'
import { ContentPanel } from '../../components/ContentPanel'
import { CredentialsSection } from './CredentialsSection'
import { SystemInfoSection } from './SystemInfoSection'
import { SettingsSaveControls } from './SettingsSaveControls'
import { SettingsEditors } from './SettingsEditors'
import { useSettingsController } from './use-settings-controller'
import { focusInvalidSetting, settingLabel } from './settings-validation'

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
  const retryButton = (
    <Button
      variant="secondary"
      size="sm"
      label={t('common.retry')}
      onClick={() => void settingsQuery.refetch()}
    />
  )
  return (
    <VStack height="calc(100dvh - 64px)" width="100%">
      <Layout
        height="fill"
        content={
          <LayoutContent isScrollable>
            <Stack padding={4} width="100%">
              <Stack as="article" gap={3} width="100%" aria-labelledby="settings-title">
                <Heading level={1} id="settings-title">
                  {t('settings.title')}
                </Heading>
                <VisuallyHidden aria-live="polite">
                  {settingsRefreshing ? t('settings.loading') : ''}
                </VisuallyHidden>
                <Stack direction="horizontal" align="start" wrap="wrap" gap={4}>
                  <Stack width={160}>
                    <SectionNav
                      value={activeSection}
                      items={navItems}
                      label={t('settings.navigation.label')}
                      appearance="ledger"
                      onNavigate={selectSection}
                      onSelect={navigateSection}
                    />
                  </Stack>

                  <StackItem size="fill">
                    <Stack gap={4}>
                      {(settingsQuery.isPending && resource === null) || initialLoading ? (
                        <Stack gap={3} role="status" aria-label={t('settings.loading')}>
                          {Array.from({ length: 6 }, (_, index) => (
                            <Skeleton key={index} height={120} radius={2} />
                          ))}
                        </Stack>
                      ) : settingsQuery.isError && resource === null ? (
                        <Banner
                          status="error"
                          role="alert"
                          title={t('settings.loadFailed')}
                          endContent={retryButton}
                        />
                      ) : base !== null && draft !== null ? (
                        <>
                          {settingsQuery.isError && (
                            <Banner
                              status="warning"
                              role="status"
                              title={t('settings.stale')}
                              endContent={retryButton}
                            />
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

                      <CredentialsSection />
                      <ContentPanel>
                        <SystemInfoSection />
                      </ContentPanel>
                    </Stack>
                  </StackItem>
                </Stack>
              </Stack>
            </Stack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider padding={2}>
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
          </LayoutFooter>
        }
      />
      {unsaved.dialog}
    </VStack>
  )
}

function SettingsValidation({
  invalidKeys,
  t,
  navigateSection,
}: Pick<ReturnType<typeof useSettingsController>, 'invalidKeys' | 't' | 'navigateSection'>) {
  if (invalidKeys.length === 0) return null
  return (
    <Banner status="error" role="alert" collapsible={false} title={t('settings.validation.title')}>
      <Stack gap={1}>
        {invalidKeys.map((key) => (
          <Stack key={key} direction="horizontal">
            <Button
              variant="ghost"
              size="sm"
              label={settingLabel(key, t)}
              onClick={() => focusInvalidSetting(key, navigateSection)}
            />
          </Stack>
        ))}
      </Stack>
    </Banner>
  )
}
