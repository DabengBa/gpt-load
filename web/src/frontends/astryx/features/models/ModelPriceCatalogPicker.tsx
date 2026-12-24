import * as stylex from '@stylexjs/stylex'
import { Badge, Button, TextInput, Icon, VStack, Text } from '@astryxdesign/core'
import { Search } from 'lucide-react'
import { useEffect, useState } from 'react'

import {
  searchModelPriceCatalog,
  type ModelPriceCatalogCandidateDto,
} from '@shared/control/resources/model-prices'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

const styles = stylex.create({
  root: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 'var(--space-2-5)',
    paddingInline: 'var(--space-3)',
  },
  hint: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  error: {
    margin: 0,
    color: 'var(--color-danger)',
    fontSize: 'var(--text-label-xs)',
  },
  results: {
    display: 'grid',
    gap: 'var(--space-1-5)',
    maxHeight: 220,
    overflowY: 'auto',
    margin: 0,
    padding: 0,
    listStyle: 'none',
  },
  item: {
    display: 'flex',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    paddingBlock: 'var(--space-1-5)',
    paddingInline: 'var(--space-2-5)',
  },
  itemMeta: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-0-5)',
  },
  itemHead: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1-5)',
  },
  modelCode: {
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
    color: 'var(--color-text)',
    overflowWrap: 'anywhere',
  },
  sub: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontVariantNumeric: 'tabular-nums',
  },
  applied: {
    margin: 0,
    color: 'var(--color-success)',
    fontSize: 'var(--text-label-xs)',
  },
})

function slotValue(value: string | null): string {
  return value ?? '—'
}

export function ModelPriceCatalogPicker({
  initialQuery = '',
  disabled = false,
  onApply,
}: {
  initialQuery?: string
  disabled?: boolean
  onApply: (candidate: ModelPriceCatalogCandidateDto) => void
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const [query, setQuery] = useState(initialQuery)
  const [items, setItems] = useState<ModelPriceCatalogCandidateDto[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [appliedHint, setAppliedHint] = useState(false)

  useEffect(() => {
    const trimmed = query.trim()
    if (trimmed === '') return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setLoading(true)
      setError('')
      void searchModelPriceCatalog(apiClient, trimmed, 12, controller.signal)
        .then((next) => {
          if (!controller.signal.aborted) {
            setItems(next)
            setLoading(false)
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setError(t('modelPrices.catalog.failed'))
            setLoading(false)
          }
        })
    }, 220)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [apiClient, query, t])

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      <TextInput
        label={t('modelPrices.catalog.label')}
        placeholder={t('modelPrices.catalog.placeholder')}
        size="sm"
        value={query}
        isDisabled={disabled}
        hasClear
        startIcon={<Icon icon={Search} size="sm" />}
        onChange={(value) => {
          setQuery(value)
          setAppliedHint(false)
          if (value.trim() === '') {
            setItems([])
            setError('')
            setLoading(false)
          }
        }}
      />
      {appliedHint && (
        <Text as="p" display="block" xstyle={styles.applied} role="status">
          {t('modelPrices.catalog.appliedHint')}
        </Text>
      )}
      {loading && (
        <Text as="p" display="block" xstyle={styles.hint} role="status">
          {t('modelPrices.catalog.searching')}
        </Text>
      )}
      {error !== '' && (
        <Text as="p" display="block" xstyle={styles.error} role="alert">
          {error}
        </Text>
      )}
      {!loading && error === '' && query.trim() !== '' && items.length === 0 && (
        <Text as="p" display="block" xstyle={styles.hint} role="status">
          {t('modelPrices.catalog.empty')}
        </Text>
      )}
      {items.length > 0 && (
        <VStack as="ul" xstyle={styles.results}>
          {items.map((item) => (
            <VStack
              as="li"
              key={`${item.source}:${item.provider_id}:${item.model_id}`}
              xstyle={styles.item}
            >
              <Text as="div" type="inherit" display="block" xstyle={styles.itemMeta}>
                <Text as="div" type="inherit" display="block" xstyle={styles.itemHead}>
                  <code {...stylex.props(styles.modelCode)}>{item.model_id}</code>
                  <Badge
                    variant={item.source === 'model_price' ? 'info' : 'neutral'}
                    label={
                      item.source === 'model_price'
                        ? t('modelPrices.catalog.sourceConfigured')
                        : t('modelPrices.catalog.sourceCatalog')
                    }
                  />
                  <Text as="span" type="inherit" xstyle={styles.sub}>
                    {item.provider_name || item.provider_id}
                  </Text>
                </Text>
                <Text as="span" type="inherit" xstyle={styles.sub}>
                  {t('modelPrices.rules.slotSummary', {
                    input: slotValue(item.prices.input),
                    output: slotValue(item.prices.output),
                    cacheRead: slotValue(item.prices.cache_read),
                    cacheWrite: slotValue(item.prices.cache_write),
                  })}
                </Text>
              </Text>
              <Button
                variant="secondary"
                size="sm"
                isDisabled={disabled}
                label={t('modelPrices.catalog.apply')}
                onClick={() => {
                  onApply(item)
                  setAppliedHint(true)
                }}
              />
            </VStack>
          ))}
        </VStack>
      )}
    </Text>
  )
}
