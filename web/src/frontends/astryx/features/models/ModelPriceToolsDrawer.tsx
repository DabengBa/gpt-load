import { Stack, Tab, TabList, Text } from '@astryxdesign/core'
import { startTransition, useId, useState } from 'react'

import { useT } from '../../app/i18n'
import { ViewSwap } from '../../components/ViewSwap'
import { DetailPanel } from '../../components/DetailPanel'
import {
  PricePreviewCard,
  PriceSearchPanel,
  RuleEditorCard,
  RuleListSection,
} from './ModelPriceToolsDrawerParts'
import { ruleToForm } from './model-price-tools-actions'
import { useModelPriceToolsState } from './model-price-tools-state'

export function ModelPriceToolsDrawer({
  isOpen,
  onClose,
  onEditPrice,
}: {
  isOpen: boolean
  onClose: () => void
  onEditPrice: (priceID: number) => void
}) {
  const t = useT()
  const id = useId()
  const [tab, setTab] = useState('search')
  const state = useModelPriceToolsState(isOpen, tab)

  return (
    <DetailPanel
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={t('modelPrices.tools.title')}
      width="wide"
    >
      <Stack direction="vertical" gap={3} paddingBlock={3}>
        <TabList
          role="tablist"
          aria-label={t('modelPrices.tools.tabsLabel')}
          value={tab}
          onChange={(next) => startTransition(() => setTab(next))}
        >
          <Tab value="search" label={t('modelPrices.tools.searchTab')} panelId={`${id}-search`} />
          <Tab value="rules" label={t('modelPrices.tools.rulesTab')} panelId={`${id}-rules`} />
        </TabList>

        <ViewSwap swapKey={tab}>
          {tab === 'search' ? (
            <PriceSearchPanel
              id={`${id}-search`}
              t={t}
              search={state.priceSearch}
              onSearchChange={state.setPriceSearch}
              status={state.priceStatus}
              onStatusChange={state.setPriceStatus}
              items={state.priceItems}
              loading={state.priceLoading}
              error={state.priceError}
              onRetry={state.bumpReloadToken}
              onEditPrice={onEditPrice}
            />
          ) : (
            <Stack direction="vertical" gap={3} paddingBlock={3} id={`${id}-rules`} role="tabpanel">
              <Text as="p" display="block" type="supporting" color="secondary">
                {t('modelPrices.rules.description')}
              </Text>

              <PricePreviewCard
                t={t}
                channels={state.channels}
                channel={state.previewChannel}
                onChannelChange={state.setPreviewChannel}
                model={state.previewModel}
                onModelChange={state.setPreviewModel}
                pending={state.previewPending}
                error={state.previewError}
                result={state.previewResult}
                onRun={() => void state.runPreview()}
              />

              <RuleEditorCard
                t={t}
                channels={state.channels}
                form={state.ruleForm}
                onFormChange={state.setRuleForm}
                saving={state.ruleSaving}
                error={state.ruleFormError}
                onErrorChange={state.setRuleFormError}
                onSave={() => void state.saveRule()}
                onApplyCatalog={state.applyCatalogToRule}
              />

              <RuleListSection
                t={t}
                search={state.ruleSearch}
                onSearchChange={state.setRuleSearch}
                rules={state.rules}
                loading={state.rulesLoading}
                error={state.rulesError}
                deletingRuleID={state.deletingRuleID}
                onEdit={(rule) => {
                  state.setRuleForm(ruleToForm(rule))
                  state.setRuleFormError('')
                }}
                onDelete={(ruleID) => void state.removeRule(ruleID)}
              />
            </Stack>
          )}
        </ViewSwap>
      </Stack>
    </DetailPanel>
  )
}
