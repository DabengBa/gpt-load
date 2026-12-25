import { useState } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import {
  type ModelPriceCatalogCandidateDto,
  type ModelPriceDto,
  type ModelPriceMatchPreviewDto,
  type ModelPriceRuleDto,
} from '@shared/control/resources/model-prices'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import {
  emptyRuleForm,
  persistRule,
  previewRuleAction,
  removeRuleAction,
  ruleValidationMessages,
  validateRuleForm,
  type RuleFormState,
} from './model-price-tools-actions'
import { useModelPriceToolsLoading } from './model-price-tools-loading'

export function useModelPriceToolsState(isOpen: boolean, tab: string) {
  const t = useT()
  const { apiClient } = useAppServices()
  const [channels, setChannels] = useState<ChannelDto[]>([])
  const [priceSearch, setPriceSearch] = useState('')
  const [priceStatus, setPriceStatus] = useState<'all' | 'pending' | 'configured'>('all')
  const [priceItems, setPriceItems] = useState<ModelPriceDto[]>([])
  const [priceLoading, setPriceLoading] = useState(true)
  const [priceError, setPriceError] = useState('')
  const [ruleSearch, setRuleSearch] = useState('')
  const [rules, setRules] = useState<ModelPriceRuleDto[]>([])
  const [rulesLoading, setRulesLoading] = useState(false)
  const [rulesError, setRulesError] = useState('')
  const [reloadToken, setReloadToken] = useState(0)
  const preview = usePricePreview()
  useModelPriceToolsLoading({
    apiClient,
    isOpen,
    tab,
    priceStatus,
    priceSearch,
    ruleSearch,
    reloadToken,
    t,
    setChannels,
    setPreviewChannel: preview.setPreviewChannel,
    setPriceItems,
    setPriceLoading,
    setPriceError,
    setRules,
    setRulesLoading,
    setRulesError,
  })

  const bumpReloadToken = () => setReloadToken((n) => n + 1)

  return {
    channels,
    priceSearch,
    setPriceSearch,
    priceStatus,
    setPriceStatus,
    priceItems,
    priceLoading,
    priceError,
    bumpReloadToken,
    ruleSearch,
    setRuleSearch,
    rules,
    rulesLoading,
    rulesError,
    ...usePriceRules(bumpReloadToken, setRulesError),
    ...preview,
  }
}
function usePriceRules(bumpReloadToken: () => void, setRulesError: (value: string) => void) {
  const { apiClient, queryClient } = useAppServices()
  const t = useT()
  const [ruleForm, setRuleForm] = useState<RuleFormState>(emptyRuleForm)
  const [ruleSaving, setRuleSaving] = useState(false)
  const [ruleFormError, setRuleFormError] = useState('')
  const [deletingRuleID, setDeletingRuleID] = useState<number | null>(null)
  async function saveRule() {
    const validationError = validateRuleForm(ruleForm)
    if (validationError !== null) {
      setRuleFormError(t(ruleValidationMessages[validationError]))
      return
    }
    setRuleSaving(true)
    setRuleFormError('')
    const result = await persistRule(apiClient, ruleForm).finally(() => setRuleSaving(false))
    if (result.kind === 'saved') {
      setRuleForm(emptyRuleForm())
      bumpReloadToken()
      void queryClient.invalidateQueries()
    } else {
      setRuleFormError(
        t(
          result.kind === 'duplicate'
            ? 'modelPrices.rules.duplicateError'
            : 'modelPrices.rules.saveFailed',
        ),
      )
    }
  }

  async function removeRule(ruleID: number) {
    setDeletingRuleID(ruleID)
    setRulesError('')
    const deleted = await removeRuleAction(apiClient, ruleID)
    if (deleted) {
      if (ruleForm.id === ruleID) setRuleForm(emptyRuleForm())
      bumpReloadToken()
      void queryClient.invalidateQueries()
    } else {
      setRulesError(t('modelPrices.rules.deleteFailed'))
    }
    setDeletingRuleID(null)
  }

  function applyCatalogToRule(candidate: ModelPriceCatalogCandidateDto) {
    setRuleForm((prev) => ({
      ...prev,
      pattern: prev.pattern.trim() === '' ? candidate.model_id : prev.pattern,
      input: candidate.prices.input ?? '',
      output: candidate.prices.output ?? '',
      cache_read: candidate.prices.cache_read ?? '',
      cache_write: candidate.prices.cache_write ?? '',
    }))
  }

  return {
    ruleForm,
    setRuleForm,
    ruleSaving,
    ruleFormError,
    setRuleFormError,
    deletingRuleID,
    saveRule,
    removeRule,
    applyCatalogToRule,
  }
}
function usePricePreview() {
  const { apiClient } = useAppServices()
  const t = useT()
  const [previewChannel, setPreviewChannel] = useState('')
  const [previewModel, setPreviewModel] = useState('')
  const [previewResult, setPreviewResult] = useState<ModelPriceMatchPreviewDto | null>(null)
  const [previewError, setPreviewError] = useState('')
  const [previewPending, setPreviewPending] = useState(false)

  async function runPreview() {
    const modelID = previewModel.trim()
    if (modelID === '' || previewChannel === '') return
    setPreviewPending(true)
    setPreviewError('')
    const outcome = await previewRuleAction(apiClient, previewChannel, modelID)
    if (outcome.failed) {
      setPreviewError(t('modelPrices.rules.previewFailed'))
      setPreviewResult(null)
    } else {
      setPreviewResult(outcome.result)
    }
    setPreviewPending(false)
  }

  return {
    runPreview,
    previewChannel,
    setPreviewChannel,
    previewModel,
    setPreviewModel,
    previewResult,
    previewError,
    previewPending,
  }
}
