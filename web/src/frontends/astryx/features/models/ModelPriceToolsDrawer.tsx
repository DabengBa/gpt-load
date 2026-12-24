import * as stylex from '@stylexjs/stylex'
import {
  Badge,
  Button,
  EmptyState,
  Selector,
  Tab,
  TabList,
  TextInput,
  Icon,
  Heading,
  VStack,
  Text,
  HStack,
  Stack,
} from '@astryxdesign/core'
import { Plus, Search, Trash2 } from 'lucide-react'
import { startTransition, useEffect, useId, useState } from 'react'

import { listChannels, type ChannelDto } from '@shared/control/resources/channels'
import {
  createModelPriceRule,
  deleteModelPriceRule,
  listModelPriceRules,
  listModelPrices,
  previewModelPriceMatch,
  updateModelPriceRule,
  type ModelPriceCatalogCandidateDto,
  type ModelPriceDto,
  type ModelPriceMatchPreviewDto,
  type ModelPriceRuleDto,
} from '@shared/control/resources/model-prices'
import { ApiError } from '@shared/http/errors'

import { useT } from '../../app/i18n'
import { ViewSwap } from '../../components/ViewSwap'
import { useAppServices } from '../../app/services'
import { DetailPanel } from '../../components/DetailPanel'
import { ModelPriceCatalogPicker } from './ModelPriceCatalogPicker'
import { ModelPriceStatusBadge } from './ModelPriceStatusBadge'

const styles = stylex.create({
  body: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-3-5)',
    paddingBlock: 'var(--space-3)',
  },
  tabPanel: {
    minWidth: 0,
  },
  filterRow: {
    display: 'grid',
    minWidth: 0,
    gridTemplateColumns: 'minmax(0, 1fr) 150px',
    gap: 'var(--space-2)',
    alignItems: 'end',
  },
  list: {
    display: 'grid',
    gap: 'var(--space-2)',
    margin: 0,
    padding: 0,
    listStyle: 'none',
  },
  card: {
    display: 'grid',
    gap: 'var(--space-1-5)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    paddingBlock: 'var(--space-2-5)',
    paddingInline: 'var(--space-3)',
  },
  cardHead: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    flexWrap: 'wrap',
  },
  identity: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1-5)',
    minWidth: 0,
  },
  code: {
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
    color: 'var(--color-text)',
    overflowWrap: 'anywhere',
  },
  meta: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    fontVariantNumeric: 'tabular-nums',
  },
  actions: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-1-5)',
  },
  formBox: {
    display: 'grid',
    gap: 'var(--space-2-5)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 'var(--space-3)',
    paddingInline: 'var(--space-3)',
  },
  formTitle: {
    margin: 0,
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
  },
  gridTwo: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) 110px',
    gap: 'var(--space-2)',
    alignItems: 'end',
  },
  gridFour: {
    display: 'grid',
    gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
    gap: 'var(--space-2)',
  },
  previewRow: {
    display: 'grid',
    gridTemplateColumns: '150px minmax(0, 1fr) auto',
    gap: 'var(--space-2)',
    alignItems: 'end',
  },
  note: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    lineHeight: 1.5,
  },
  error: {
    margin: 0,
    color: 'var(--color-danger)',
    fontSize: 'var(--text-label-xs)',
  },
  previewStatus: {
    margin: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-label-xs)',
  },
})

function slotText(value: string | null): string {
  return value ?? '—'
}

function emptyRuleForm() {
  return {
    id: null as number | null,
    channel_id: '',
    pattern: '',
    priority: '0',
    input: '',
    output: '',
    cache_read: '',
    cache_write: '',
  }
}

function nullableInput(raw: string): string | null {
  const trimmed = raw.trim()
  return trimmed === '' ? null : trimmed
}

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
  const { apiClient, queryClient } = useAppServices()
  const [tab, setTab] = useState('search')
  const [channels, setChannels] = useState<ChannelDto[]>([])

  // Price search state
  const [priceSearch, setPriceSearch] = useState('')
  const [priceStatus, setPriceStatus] = useState<'all' | 'pending' | 'configured'>('all')
  const [priceItems, setPriceItems] = useState<ModelPriceDto[]>([])
  const [priceLoading, setPriceLoading] = useState(false)
  const [priceError, setPriceError] = useState('')

  // Rules state
  const [ruleSearch, setRuleSearch] = useState('')
  const [rules, setRules] = useState<ModelPriceRuleDto[]>([])
  const [rulesLoading, setRulesLoading] = useState(false)
  const [rulesError, setRulesError] = useState('')
  const [ruleForm, setRuleForm] = useState(emptyRuleForm)
  const [ruleSaving, setRuleSaving] = useState(false)
  const [ruleFormError, setRuleFormError] = useState('')
  const [deletingRuleID, setDeletingRuleID] = useState<number | null>(null)
  const [reloadToken, setReloadToken] = useState(0)

  // Preview state
  const [previewChannel, setPreviewChannel] = useState('')
  const [previewModel, setPreviewModel] = useState('')
  const [previewResult, setPreviewResult] = useState<ModelPriceMatchPreviewDto | null>(null)
  const [previewError, setPreviewError] = useState('')
  const [previewPending, setPreviewPending] = useState(false)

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
  }, [apiClient, isOpen])

  useEffect(() => {
    if (!isOpen || tab !== 'search') return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setPriceLoading(true)
      setPriceError('')
      void listModelPrices(
        apiClient,
        {
          usage: 'all',
          status: priceStatus,
          search: priceSearch,
          page: 1,
          page_size: 50,
        },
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
            setPriceError(t('modelPrices.search.failed'))
            setPriceLoading(false)
          }
        })
    }, 200)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [apiClient, isOpen, priceSearch, priceStatus, t, tab])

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
            setRulesError(t('modelPrices.rules.loadFailed'))
            setRulesLoading(false)
          }
        })
    }, 150)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [apiClient, isOpen, reloadToken, ruleSearch, t, tab])

  const channelOptions = [
    { value: '', label: t('modelPrices.rules.allChannels') },
    ...channels.map((ch) => ({ value: ch.channel_id, label: ch.name || ch.channel_id })),
  ]
  const previewChannelOptions = channels.map((ch) => ({
    value: ch.channel_id,
    label: ch.name || ch.channel_id,
  }))

  async function saveRule() {
    const pattern = ruleForm.pattern.trim()
    if (pattern === '') {
      setRuleFormError(t('modelPrices.rules.patternRequired'))
      return
    }
    const input = nullableInput(ruleForm.input)
    const output = nullableInput(ruleForm.output)
    const cacheRead = nullableInput(ruleForm.cache_read)
    const cacheWrite = nullableInput(ruleForm.cache_write)
    if (input === null && output === null && cacheRead === null && cacheWrite === null) {
      setRuleFormError(t('modelPrices.rules.priceRequired'))
      return
    }
    const priority = Number.parseInt(ruleForm.priority, 10)
    setRuleSaving(true)
    setRuleFormError('')
    try {
      const payload = {
        channel_id: ruleForm.channel_id,
        pattern,
        priority: Number.isFinite(priority) ? priority : 0,
        input,
        output,
        cache_read: cacheRead,
        cache_write: cacheWrite,
        context_tiers: [],
        mode_schedules: {},
      }
      if (ruleForm.id === null) {
        await createModelPriceRule(apiClient, payload)
      } else {
        await updateModelPriceRule(apiClient, ruleForm.id, payload)
      }
      setRuleForm(emptyRuleForm())
      setReloadToken((n) => n + 1)
      void queryClient.invalidateQueries()
    } catch (err) {
      if (err instanceof ApiError && err.code === 'MODEL_PRICE_RULE_DUPLICATE') {
        setRuleFormError(t('modelPrices.rules.duplicateError'))
      } else {
        setRuleFormError(t('modelPrices.rules.saveFailed'))
      }
    } finally {
      setRuleSaving(false)
    }
  }

  async function removeRule(ruleID: number) {
    setDeletingRuleID(ruleID)
    setRulesError('')
    try {
      await deleteModelPriceRule(apiClient, ruleID)
      if (ruleForm.id === ruleID) setRuleForm(emptyRuleForm())
      setReloadToken((n) => n + 1)
      void queryClient.invalidateQueries()
    } catch {
      setRulesError(t('modelPrices.rules.deleteFailed'))
    } finally {
      setDeletingRuleID(null)
    }
  }

  async function runPreview() {
    const modelID = previewModel.trim()
    if (modelID === '' || previewChannel === '') return
    setPreviewPending(true)
    setPreviewError('')
    try {
      setPreviewResult(await previewModelPriceMatch(apiClient, previewChannel, modelID))
    } catch {
      setPreviewError(t('modelPrices.rules.previewFailed'))
      setPreviewResult(null)
    } finally {
      setPreviewPending(false)
    }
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

  return (
    <DetailPanel
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={t('modelPrices.tools.title')}
      width="wide"
    >
      <Stack xstyle={styles.body}>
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
            <Text
              as="div"
              type="inherit"
              display="block"
              id={`${id}-search`}
              role="tabpanel"
              xstyle={styles.tabPanel}
            >
              <Stack xstyle={styles.body}>
                <Stack xstyle={styles.filterRow}>
                  <TextInput
                    label={t('modelPrices.search.label')}
                    placeholder={t('modelPrices.search.placeholder')}
                    size="sm"
                    value={priceSearch}
                    hasClear
                    startIcon={<Icon icon={Search} size="sm" />}
                    onChange={setPriceSearch}
                  />
                  <Selector
                    label={t('modelPrices.search.statusLabel')}
                    size="sm"
                    value={priceStatus}
                    options={[
                      { value: 'all', label: t('modelPrices.search.statusAll') },
                      { value: 'pending', label: t('modelPrices.search.statusPending') },
                      { value: 'configured', label: t('modelPrices.search.statusConfigured') },
                    ]}
                    onChange={(value) => setPriceStatus(value as 'all' | 'pending' | 'configured')}
                  />
                </Stack>
                {priceLoading && (
                  <Text as="p" display="block" xstyle={styles.note} role="status">
                    {t('modelPrices.search.loading')}
                  </Text>
                )}
                {priceError !== '' && (
                  <Text as="p" display="block" xstyle={styles.error} role="alert">
                    {priceError}
                  </Text>
                )}
                {!priceLoading && priceError === '' && priceItems.length === 0 && (
                  <EmptyState title={t('modelPrices.search.empty')} />
                )}
                {priceItems.length > 0 && (
                  <VStack as="ul" xstyle={styles.list}>
                    {priceItems.map((item) => (
                      <VStack as="li" key={item.id} xstyle={styles.card}>
                        <HStack xstyle={styles.cardHead}>
                          <HStack xstyle={styles.identity}>
                            <code {...stylex.props(styles.code)}>{item.model_id}</code>
                            <ModelPriceStatusBadge price={item} />
                            <Text as="span" type="inherit" xstyle={styles.meta}>
                              {item.channel_name || item.channel_id}
                            </Text>
                          </HStack>
                          <Button
                            variant="secondary"
                            size="sm"
                            label={t('modelPrices.search.edit')}
                            onClick={() => onEditPrice(item.id)}
                          />
                        </HStack>
                        <Text as="span" type="inherit" xstyle={styles.meta}>
                          {t('modelPrices.rules.slotSummary', {
                            input: slotText(item.prices.input),
                            output: slotText(item.prices.output),
                            cacheRead: slotText(item.prices.cache_read),
                            cacheWrite: slotText(item.prices.cache_write),
                          })}
                        </Text>
                      </VStack>
                    ))}
                  </VStack>
                )}
              </Stack>
            </Text>
          ) : (
            <Text
              as="div"
              type="inherit"
              display="block"
              id={`${id}-rules`}
              role="tabpanel"
              xstyle={styles.tabPanel}
            >
              <Stack xstyle={styles.body}>
                <Text as="p" display="block" xstyle={styles.note}>
                  {t('modelPrices.rules.description')}
                </Text>

                <Stack xstyle={styles.formBox}>
                  <Heading level={3} xstyle={styles.formTitle}>
                    {t('modelPrices.rules.previewTitle')}
                  </Heading>
                  <Stack xstyle={styles.previewRow}>
                    <Selector
                      label={t('modelPrices.rules.channelLabel')}
                      size="sm"
                      value={previewChannel}
                      options={previewChannelOptions}
                      onChange={setPreviewChannel}
                    />
                    <TextInput
                      label={t('modelPrices.rules.previewModelLabel')}
                      placeholder={t('modelPrices.rules.previewModelPlaceholder')}
                      size="sm"
                      value={previewModel}
                      onChange={setPreviewModel}
                    />
                    <Button
                      variant="secondary"
                      size="sm"
                      isLoading={previewPending}
                      isDisabled={previewChannel === '' || previewModel.trim() === ''}
                      label={t('modelPrices.rules.previewAction')}
                      onClick={() => void runPreview()}
                    />
                  </Stack>
                  {previewError !== '' && (
                    <Text as="p" display="block" xstyle={styles.error} role="alert">
                      {previewError}
                    </Text>
                  )}
                  {previewResult !== null && (
                    <Text as="p" display="block" xstyle={styles.previewStatus} role="status">
                      {previewResult.match_kind === 'exact'
                        ? t('modelPrices.rules.previewExact')
                        : previewResult.match_kind === 'pattern'
                          ? t('modelPrices.rules.previewPattern', {
                              pattern: previewResult.matched_pattern ?? '',
                            })
                          : t('modelPrices.rules.previewNone')}
                      {previewResult.prices
                        ? ` · ${t('modelPrices.rules.slotSummary', {
                            input: slotText(previewResult.prices.input),
                            output: slotText(previewResult.prices.output),
                            cacheRead: slotText(previewResult.prices.cache_read),
                            cacheWrite: slotText(previewResult.prices.cache_write),
                          })}`
                        : ''}
                    </Text>
                  )}
                </Stack>

                <Stack xstyle={styles.formBox}>
                  <Heading level={3} xstyle={styles.formTitle}>
                    {ruleForm.id === null
                      ? t('modelPrices.rules.addTitle')
                      : t('modelPrices.rules.editTitle')}
                  </Heading>
                  <Stack xstyle={styles.gridTwo}>
                    <TextInput
                      label={t('modelPrices.rules.patternLabel')}
                      placeholder={t('modelPrices.rules.patternPlaceholder')}
                      size="sm"
                      value={ruleForm.pattern}
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, pattern: value }))}
                    />
                    <TextInput
                      label={t('modelPrices.rules.priorityLabel')}
                      size="sm"
                      value={ruleForm.priority}
                      inputMode="numeric"
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, priority: value }))}
                    />
                  </Stack>
                  <Selector
                    label={t('modelPrices.rules.channelLabel')}
                    size="sm"
                    value={ruleForm.channel_id}
                    options={channelOptions}
                    onChange={(value) => setRuleForm((prev) => ({ ...prev, channel_id: value }))}
                  />
                  <ModelPriceCatalogPicker disabled={ruleSaving} onApply={applyCatalogToRule} />
                  <Stack xstyle={styles.gridFour}>
                    <TextInput
                      label={t('modelPrices.fields.input')}
                      size="sm"
                      value={ruleForm.input}
                      inputMode="decimal"
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, input: value }))}
                    />
                    <TextInput
                      label={t('modelPrices.fields.output')}
                      size="sm"
                      value={ruleForm.output}
                      inputMode="decimal"
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, output: value }))}
                    />
                    <TextInput
                      label={t('modelPrices.fields.cache_read')}
                      size="sm"
                      value={ruleForm.cache_read}
                      inputMode="decimal"
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, cache_read: value }))}
                    />
                    <TextInput
                      label={t('modelPrices.fields.cache_write')}
                      size="sm"
                      value={ruleForm.cache_write}
                      inputMode="decimal"
                      onChange={(value) => setRuleForm((prev) => ({ ...prev, cache_write: value }))}
                    />
                  </Stack>
                  {ruleFormError !== '' && (
                    <Text as="p" display="block" xstyle={styles.error} role="alert">
                      {ruleFormError}
                    </Text>
                  )}
                  <HStack xstyle={styles.actions}>
                    <Button
                      variant="primary"
                      size="sm"
                      isLoading={ruleSaving}
                      icon={ruleForm.id === null ? <Icon icon={Plus} size="sm" /> : undefined}
                      label={
                        ruleForm.id === null
                          ? t('modelPrices.rules.create')
                          : t('modelPrices.rules.save')
                      }
                      onClick={() => void saveRule()}
                    />
                    {ruleForm.id !== null && (
                      <Button
                        variant="ghost"
                        size="sm"
                        isDisabled={ruleSaving}
                        label={t('modelPrices.rules.cancel')}
                        onClick={() => {
                          setRuleForm(emptyRuleForm())
                          setRuleFormError('')
                        }}
                      />
                    )}
                  </HStack>
                </Stack>

                <TextInput
                  label={t('modelPrices.rules.searchLabel')}
                  placeholder={t('modelPrices.rules.searchPlaceholder')}
                  size="sm"
                  value={ruleSearch}
                  hasClear
                  startIcon={<Icon icon={Search} size="sm" />}
                  onChange={setRuleSearch}
                />
                {rulesLoading && (
                  <Text as="p" display="block" xstyle={styles.note} role="status">
                    {t('modelPrices.rules.loading')}
                  </Text>
                )}
                {rulesError !== '' && (
                  <Text as="p" display="block" xstyle={styles.error} role="alert">
                    {rulesError}
                  </Text>
                )}
                {!rulesLoading && rulesError === '' && rules.length === 0 && (
                  <EmptyState title={t('modelPrices.rules.empty')} />
                )}
                {rules.length > 0 && (
                  <VStack as="ul" xstyle={styles.list}>
                    {rules.map((rule) => (
                      <VStack as="li" key={rule.id} xstyle={styles.card}>
                        <HStack xstyle={styles.cardHead}>
                          <HStack xstyle={styles.identity}>
                            <code {...stylex.props(styles.code)}>{rule.pattern}</code>
                            <Badge
                              variant="neutral"
                              label={rule.channel_name || t('modelPrices.rules.allChannels')}
                            />
                            <Badge variant="info" label={`P${rule.priority}`} />
                          </HStack>
                          <HStack xstyle={styles.actions}>
                            <Button
                              variant="secondary"
                              size="sm"
                              label={t('modelPrices.rules.edit')}
                              onClick={() => {
                                setRuleForm({
                                  id: rule.id,
                                  channel_id: rule.channel_id,
                                  pattern: rule.pattern,
                                  priority: String(rule.priority),
                                  input: rule.prices.input ?? '',
                                  output: rule.prices.output ?? '',
                                  cache_read: rule.prices.cache_read ?? '',
                                  cache_write: rule.prices.cache_write ?? '',
                                })
                                setRuleFormError('')
                              }}
                            />
                            <Button
                              variant="ghost"
                              size="sm"
                              isLoading={deletingRuleID === rule.id}
                              icon={<Icon icon={Trash2} size="sm" />}
                              label={t('modelPrices.rules.delete')}
                              onClick={() => void removeRule(rule.id)}
                            />
                          </HStack>
                        </HStack>
                        <Text as="span" type="inherit" xstyle={styles.meta}>
                          {t('modelPrices.rules.slotSummary', {
                            input: slotText(rule.prices.input),
                            output: slotText(rule.prices.output),
                            cacheRead: slotText(rule.prices.cache_read),
                            cacheWrite: slotText(rule.prices.cache_write),
                          })}
                        </Text>
                      </VStack>
                    ))}
                  </VStack>
                )}
              </Stack>
            </Text>
          )}
        </ViewSwap>
      </Stack>
    </DetailPanel>
  )
}
