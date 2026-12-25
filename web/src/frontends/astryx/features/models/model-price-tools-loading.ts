import { useEffect } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import { listChannels } from '@shared/control/resources/channels'
import {
  listModelPriceRules,
  listModelPrices,
  type ModelPriceDto,
  type ModelPriceRuleDto,
} from '@shared/control/resources/model-prices'

import type { ApiClientWithResponse } from '@shared/http/client'
import type { MessageId } from '@shared/i18n/message-ids'
import type { useT } from '../../app/i18n'

export function useModelPriceToolsLoading({
  apiClient,
  isOpen,
  tab,
  priceStatus,
  priceSearch,
  ruleSearch,
  reloadToken,
  t,
  setChannels,
  setPreviewChannel,
  setPriceItems,
  setPriceLoading,
  setPriceError,
  setRules,
  setRulesLoading,
  setRulesError,
}: {
  apiClient: ApiClientWithResponse
  isOpen: boolean
  tab: string
  priceStatus: 'all' | 'pending' | 'configured'
  priceSearch: string
  ruleSearch: string
  reloadToken: number
  t: ReturnType<typeof useT>
  setChannels: (items: ChannelDto[]) => void
  setPreviewChannel: (update: (current: string) => string) => void
  setPriceItems: (items: ModelPriceDto[]) => void
  setPriceLoading: (loading: boolean) => void
  setPriceError: (error: string) => void
  setRules: (items: ModelPriceRuleDto[]) => void
  setRulesLoading: (loading: boolean) => void
  setRulesError: (error: string) => void
}) {
  useEffect(() => {
    if (!isOpen) return
    const controller = new AbortController()
    void listChannels(apiClient, '', controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) {
          setChannels(response.items)
          setPreviewChannel((current) => current || response.items[0]?.channel_id || '')
        }
      })
      .catch(() => {
        // Channel list enhances labels; fallback uses channel IDs.
      })
    return () => controller.abort()
  }, [apiClient, isOpen, setChannels, setPreviewChannel])

  useEffect(() => {
    if (!isOpen || tab !== 'search') return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setPriceLoading(true)
      setPriceError('')
      void listModelPrices(
        apiClient,
        { usage: 'all', status: priceStatus, search: priceSearch, page: 1, page_size: 50 },
        controller.signal,
      )
        .then((resp) => {
          if (!controller.signal.aborted) {
            setPriceItems(resp.items)
            setPriceLoading(false)
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setPriceItems([])
            setPriceError(t('modelPrices.search.failed' as MessageId))
            setPriceLoading(false)
          }
        })
    }, 200)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    apiClient,
    isOpen,
    priceSearch,
    priceStatus,
    reloadToken,
    setPriceError,
    setPriceItems,
    setPriceLoading,
    t,
    tab,
  ])

  useEffect(() => {
    if (!isOpen || tab !== 'rules') return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setRulesLoading(true)
      setRulesError('')
      void listModelPriceRules(apiClient, ruleSearch, controller.signal)
        .then((items) => {
          if (!controller.signal.aborted) {
            setRules(items)
            setRulesLoading(false)
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setRulesError(t('modelPrices.rules.loadFailed' as MessageId))
            setRulesLoading(false)
          }
        })
    }, 150)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [apiClient, isOpen, reloadToken, ruleSearch, setRules, setRulesError, setRulesLoading, t, tab])
}
