import { useEffect, useRef, useState } from 'react'
import * as stylex from '@stylexjs/stylex'
import { TextInput, Pagination, EmptyState, Skeleton, Button, Banner, Text } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { modelCollectionQueryOptions } from '@shared/control/resources/models'
import { useAppServices } from '../../app/services'
import { useT } from '../../app/i18n'
import { useDebouncedAction } from '../../app/use-debounced-action'
import { ContentPanel } from '../../components/ContentPanel'

const styles = stylex.create({
  panel: { minWidth: 0, paddingTop: '16px' },
  content: { display: 'grid', gap: '16px', minWidth: 0 },
  row: {
    display: 'grid',
    gap: '8px',
    paddingBlock: '12px',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border)',
  },
  prices: { display: 'flex', flexWrap: 'wrap', gap: '12px' },
})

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
    <section {...stylex.props(styles.panel)} data-testid="schedule-read-only">
      <ContentPanel>
        <Text as="div" type="inherit" display="block" xstyle={styles.content}>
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
            <Text as="div" type="inherit" display="block" key={item.client_model} xstyle={styles.row}>
              <strong>{item.client_model}</strong>
              <Text as="span" type="inherit">{item.protocols.join(', ')}</Text>
              {item.upstream_models.map(({ price }) => (
                <Text as="div" type="inherit" display="block" key={price.id} xstyle={styles.prices}>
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
                </Text>
              ))}
            </Text>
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
        </Text>
      </ContentPanel>
    </section>
  )
}
