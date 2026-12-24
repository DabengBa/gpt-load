import { useEffect, useRef, useState } from 'react'
import { Banner, Button, Divider, EmptyState, Pagination, Skeleton, Stack, Text, TextInput } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { modelCollectionQueryOptions } from '@shared/control/resources/models'
import { useAppServices } from '../../app/services'
import { useT } from '../../app/i18n'
import { useDebouncedAction } from '../../app/use-debounced-action'
import { ContentPanel } from '../../components/ContentPanel'

export function ScheduleAccessReadOnly({ externalModel }: { externalModel?: string }) {
  const { apiClient } = useAppServices()
  const t = useT()
  const [q, setQ] = useState(externalModel ?? '')
  const qRef = useRef(q)
  useEffect(() => {
    qRef.current = q
  }, [q])
  const [committedQ, setCommittedQ] = useState(externalModel ?? '')
  const [page, setPage] = useState(1)
  const [committedPage, setCommittedPage] = useState(1)
  const debounce = useDebouncedAction(300)
  const [lastExternalModel, setLastExternalModel] = useState(externalModel)
  if (lastExternalModel !== externalModel) {
    setLastExternalModel(externalModel)
    debounce.cancel()
    setQ(externalModel ?? '')
    setCommittedQ(externalModel ?? '')
    setPage(1)
    setCommittedPage(1)
  }
  const query = useQuery(
    modelCollectionQueryOptions(
      apiClient,
      {
        group_status: 'enabled',
        pricing_status: 'all',
        page: committedPage,
        page_size: 10,
        q: committedQ,
      },
      true,
    ),
  )
  return (
    <Stack as="section" paddingBlockStart={4} data-testid="schedule-read-only">
      <ContentPanel>
        <Stack gap={4}>
          <TextInput
            label={t('monitor.schedule.panel.model')}
            value={q}
            onChange={(value) => {
              setQ(value)
              qRef.current = value
              debounce.schedule(() => {
                setCommittedQ(qRef.current)
                setCommittedPage(1)
                setPage(1)
              })
            }}
          />
          {query.isPending && <Skeleton height={44} radius={2} />}
          {query.isError && (
            <Banner
              status="error"
              title={t('monitor.schedule.panel.indexFailed')}
              endContent={
                <Button
                  label={t('monitor.schedule.panel.retry')}
                  onClick={() => void query.refetch()}
                />
              }
            />
          )}
          {query.data?.items.length === 0 && (
            <EmptyState title={t('monitor.schedule.detail.noEntries')} />
          )}
          {query.data?.items.map((item) => (
            <Stack key={item.client_model}>
              <Stack gap={2} paddingBlock={3}>
                <strong>{item.client_model}</strong>
                <Text as="span" type="inherit">{item.protocols.join(', ')}</Text>
                {item.upstream_models.map(({ price }) => (
                  <Stack key={price.id} direction="horizontal" wrap="wrap" gap={3}>
                    <Text as="span" type="inherit">
                      {price.model_id} / {price.channel_name}
                    </Text>
                    <Text as="span" type="inherit">
                      {t('modelPrices.fields.input')}:{' '}
                      {price.prices.input ?? t('models.filters.pricingStatus.pending')}
                    </Text>
                    <Text as="span" type="inherit">
                      {t('modelPrices.fields.output')}:{' '}
                      {price.prices.output ?? t('models.filters.pricingStatus.pending')}
                    </Text>
                    <Text as="span" type="inherit">{t('models.status.unit')}</Text>
                  </Stack>
                ))}
              </Stack>
              <Divider />
            </Stack>
          ))}
          {query.data && (
            <Pagination
              page={page}
              totalItems={query.data.pagination.total_items}
              totalPages={query.data.pagination.total_pages}
              pageSize={10}
              onChange={(nextPage) => {
                debounce.schedule(() => {
                  setCommittedQ(qRef.current)
                  setCommittedPage(nextPage)
                  setPage(nextPage)
                })
              }}
              size="sm"
            />
          )}
        </Stack>
      </ContentPanel>
    </Stack>
  )
}
