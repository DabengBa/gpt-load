import {
  Badge,
  Button,
  Card,
  Code,
  Icon,
  ScrollableArea,
  Stack,
  Text,
  TextInput,
} from '@astryxdesign/core'
import { Search } from 'lucide-react'
import { useEffect, useState } from 'react'

import {
  searchModelPriceCatalog,
  type ModelPriceCatalogCandidateDto,
} from '@shared/control/resources/model-prices'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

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
    <Card variant="muted" padding={3}>
      <Stack direction="vertical" gap={2}>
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
          <Text as="p" display="block" type="supporting" color="accent" role="status">
            {t('modelPrices.catalog.appliedHint')}
          </Text>
        )}
        {loading && (
          <Text as="p" display="block" type="supporting" color="secondary" role="status">
            {t('modelPrices.catalog.searching')}
          </Text>
        )}
        {error !== '' && (
          <Text as="p" display="block" type="supporting" color="primary" role="alert">
            {error}
          </Text>
        )}
        {!loading && error === '' && query.trim() !== '' && items.length === 0 && (
          <Text as="p" display="block" type="supporting" color="secondary" role="status">
            {t('modelPrices.catalog.empty')}
          </Text>
        )}
        {items.length > 0 && (
          <ScrollableArea height={220} label={t('modelPrices.catalog.label')}>
            <Stack as="ul" direction="vertical" gap={2}>
              {items.map((item) => (
                <Card
                  key={`${item.source}:${item.provider_id}:${item.model_id}`}
                  variant="default"
                  padding={2}
                >
                  <Stack direction="horizontal" align="center" justify="between" gap={2}>
                    <Stack direction="vertical" gap={1}>
                      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                        <Code>{item.model_id}</Code>
                        <Badge
                          variant={item.source === 'model_price' ? 'info' : 'neutral'}
                          label={
                            item.source === 'model_price'
                              ? t('modelPrices.catalog.sourceConfigured')
                              : t('modelPrices.catalog.sourceCatalog')
                          }
                        />
                        <Text as="span" type="supporting" color="secondary">
                          {item.provider_name || item.provider_id}
                        </Text>
                      </Stack>
                      <Text as="span" type="supporting" color="secondary">
                        {t('modelPrices.rules.slotSummary', {
                          input: slotValue(item.prices.input),
                          output: slotValue(item.prices.output),
                          cacheRead: slotValue(item.prices.cache_read),
                          cacheWrite: slotValue(item.prices.cache_write),
                        })}
                      </Text>
                    </Stack>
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
                  </Stack>
                </Card>
              ))}
            </Stack>
          </ScrollableArea>
        )}
      </Stack>
    </Card>
  )
}
