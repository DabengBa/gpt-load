import {
  Badge,
  Button,
  Card,
  Code,
  EmptyState,
  Grid,
  Heading,
  Icon,
  Selector,
  Stack,
  StackItem,
  Text,
  TextInput,
} from '@astryxdesign/core'
import { Plus, Search, Trash2 } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  ModelPriceCatalogCandidateDto,
  ModelPriceDto,
  ModelPriceMatchPreviewDto,
  ModelPriceRuleDto,
} from '@shared/control/resources/model-prices'
import type { MessageId } from '@shared/i18n/message-ids'

import { ModelPriceCatalogPicker } from './ModelPriceCatalogPicker'
import { ModelPriceStatusBadge } from './ModelPriceStatusBadge'
import { emptyRuleForm, slotText, type RuleFormState } from './model-price-tools-actions'

type T = (id: MessageId, values?: Record<string, string | number>) => string

export interface PriceSearchPanelProps {
  id: string
  t: T
  search: string
  onSearchChange: (value: string) => void
  status: 'all' | 'pending' | 'configured'
  onStatusChange: (value: 'all' | 'pending' | 'configured') => void
  items: ModelPriceDto[]
  loading: boolean
  error: string
  onRetry: () => void
  onEditPrice: (priceID: number) => void
}

export function PriceSearchPanel({
  id,
  t,
  search,
  onSearchChange,
  status,
  onStatusChange,
  items,
  loading,
  error,
  onRetry,
  onEditPrice,
}: PriceSearchPanelProps) {
  return (
    <Stack direction="vertical" gap={3} paddingBlock={3} id={id} role="tabpanel">
      <Stack direction="horizontal" align="end" gap={2}>
        <StackItem size="fill">
          <TextInput
            label={t('modelPrices.search.label')}
            placeholder={t('modelPrices.search.placeholder')}
            size="sm"
            value={search}
            hasClear
            startIcon={<Icon icon={Search} size="sm" />}
            onChange={onSearchChange}
          />
        </StackItem>
        <StackItem size="static">
          <Selector
            label={t('modelPrices.search.statusLabel')}
            size="sm"
            value={status}
            options={[
              { value: 'all', label: t('modelPrices.search.statusAll') },
              { value: 'pending', label: t('modelPrices.search.statusPending') },
              { value: 'configured', label: t('modelPrices.search.statusConfigured') },
            ]}
            onChange={(value) => onStatusChange(value as 'all' | 'pending' | 'configured')}
          />
        </StackItem>
      </Stack>
      {loading && (
        <Text as="p" display="block" type="supporting" color="secondary" role="status">
          {t('modelPrices.search.loading')}
        </Text>
      )}
      {error !== '' && (
        <Stack direction="horizontal" align="center" gap={2}>
          <Text as="p" type="supporting" color="primary" role="alert">
            {error}
          </Text>
          <Button size="sm" label={t('common.retry')} onClick={onRetry} />
        </Stack>
      )}
      {!loading && error === '' && items.length === 0 && (
        <EmptyState title={t('modelPrices.search.empty')} />
      )}
      {items.length > 0 && (
        <Stack as="ul" direction="vertical" gap={2}>
          {items.map((item) => (
            <Card key={item.id} variant="default" padding={3}>
              <Stack direction="vertical" gap={1}>
                <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
                  <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                    <Code>{item.model_id}</Code>
                    <ModelPriceStatusBadge price={item} />
                    <Text as="span" type="supporting" color="secondary">
                      {item.channel_name || item.channel_id}
                    </Text>
                  </Stack>
                  <Button
                    variant="secondary"
                    size="sm"
                    label={t('modelPrices.search.edit')}
                    onClick={() => onEditPrice(item.id)}
                  />
                </Stack>
                <Text as="span" type="supporting" color="secondary">
                  {t('modelPrices.rules.slotSummary', {
                    input: slotText(item.prices.input),
                    output: slotText(item.prices.output),
                    cacheRead: slotText(item.prices.cache_read),
                    cacheWrite: slotText(item.prices.cache_write),
                  })}
                </Text>
              </Stack>
            </Card>
          ))}
        </Stack>
      )}
    </Stack>
  )
}

export interface PricePreviewCardProps {
  t: T
  channels: ChannelDto[]
  channel: string
  onChannelChange: (value: string) => void
  model: string
  onModelChange: (value: string) => void
  pending: boolean
  error: string
  result: ModelPriceMatchPreviewDto | null
  onRun: () => void
}

export function PricePreviewCard({
  t,
  channels,
  channel,
  onChannelChange,
  model,
  onModelChange,
  pending,
  error,
  result,
  onRun,
}: PricePreviewCardProps) {
  const previewChannelOptions = channels.map((ch) => ({
    value: ch.channel_id,
    label: ch.name || ch.channel_id,
  }))
  return (
    <Card variant="muted" padding={3}>
      <Stack direction="vertical" gap={2}>
        <Heading level={3}>{t('modelPrices.rules.previewTitle')}</Heading>
        <Stack direction="horizontal" align="end" gap={2} wrap="wrap">
          <StackItem size="static">
            <Selector
              label={t('modelPrices.rules.channelLabel')}
              size="sm"
              value={channel}
              options={previewChannelOptions}
              onChange={onChannelChange}
            />
          </StackItem>
          <StackItem size="fill">
            <TextInput
              label={t('modelPrices.rules.previewModelLabel')}
              placeholder={t('modelPrices.rules.previewModelPlaceholder')}
              size="sm"
              value={model}
              onChange={onModelChange}
            />
          </StackItem>
          <StackItem size="static">
            <Button
              variant="secondary"
              size="sm"
              isLoading={pending}
              isDisabled={channel === '' || model.trim() === ''}
              label={t('modelPrices.rules.previewAction')}
              onClick={onRun}
            />
          </StackItem>
        </Stack>
        {error !== '' && (
          <Text as="p" display="block" type="supporting" color="primary" role="alert">
            {error}
          </Text>
        )}
        {result !== null && (
          <Text as="p" display="block" type="supporting" role="status">
            {result.match_kind === 'exact'
              ? t('modelPrices.rules.previewExact')
              : result.match_kind === 'pattern'
                ? t('modelPrices.rules.previewPattern', {
                    pattern: result.matched_pattern ?? '',
                  })
                : t('modelPrices.rules.previewNone')}
            {result.prices
              ? ` · ${t('modelPrices.rules.slotSummary', {
                  input: slotText(result.prices.input),
                  output: slotText(result.prices.output),
                  cacheRead: slotText(result.prices.cache_read),
                  cacheWrite: slotText(result.prices.cache_write),
                })}`
              : ''}
          </Text>
        )}
      </Stack>
    </Card>
  )
}

export interface RuleEditorCardProps {
  t: T
  channels: ChannelDto[]
  form: RuleFormState
  onFormChange: (update: (prev: RuleFormState) => RuleFormState) => void
  saving: boolean
  error: string
  onErrorChange: (value: string) => void
  onSave: () => void
  onApplyCatalog: (candidate: ModelPriceCatalogCandidateDto) => void
}

export function RuleEditorCard({
  t,
  channels,
  form,
  onFormChange,
  saving,
  error,
  onErrorChange,
  onSave,
  onApplyCatalog,
}: RuleEditorCardProps) {
  const channelOptions = [
    { value: '', label: t('modelPrices.rules.allChannels') },
    ...channels.map((ch) => ({ value: ch.channel_id, label: ch.name || ch.channel_id })),
  ]
  return (
    <Card variant="muted" padding={3}>
      <Stack direction="vertical" gap={2}>
        <Heading level={3}>
          {form.id === null ? t('modelPrices.rules.addTitle') : t('modelPrices.rules.editTitle')}
        </Heading>
        <Stack direction="horizontal" align="end" gap={2}>
          <StackItem size="fill">
            <TextInput
              label={t('modelPrices.rules.patternLabel')}
              placeholder={t('modelPrices.rules.patternPlaceholder')}
              size="sm"
              value={form.pattern}
              onChange={(value) => onFormChange((prev) => ({ ...prev, pattern: value }))}
            />
          </StackItem>
          <StackItem size="static">
            <TextInput
              label={t('modelPrices.rules.priorityLabel')}
              size="sm"
              value={form.priority}
              inputMode="numeric"
              onChange={(value) => onFormChange((prev) => ({ ...prev, priority: value }))}
            />
          </StackItem>
        </Stack>
        <Selector
          label={t('modelPrices.rules.channelLabel')}
          size="sm"
          value={form.channel_id}
          options={channelOptions}
          onChange={(value) => onFormChange((prev) => ({ ...prev, channel_id: value }))}
        />
        <ModelPriceCatalogPicker disabled={saving} onApply={onApplyCatalog} />
        <Grid columns={2} gap={2}>
          <TextInput
            label={t('modelPrices.fields.input')}
            size="sm"
            value={form.input}
            inputMode="decimal"
            onChange={(value) => onFormChange((prev) => ({ ...prev, input: value }))}
          />
          <TextInput
            label={t('modelPrices.fields.output')}
            size="sm"
            value={form.output}
            inputMode="decimal"
            onChange={(value) => onFormChange((prev) => ({ ...prev, output: value }))}
          />
          <TextInput
            label={t('modelPrices.fields.cache_read')}
            size="sm"
            value={form.cache_read}
            inputMode="decimal"
            onChange={(value) => onFormChange((prev) => ({ ...prev, cache_read: value }))}
          />
          <TextInput
            label={t('modelPrices.fields.cache_write')}
            size="sm"
            value={form.cache_write}
            inputMode="decimal"
            onChange={(value) => onFormChange((prev) => ({ ...prev, cache_write: value }))}
          />
        </Grid>
        {error !== '' && (
          <Text as="p" display="block" type="supporting" color="primary" role="alert">
            {error}
          </Text>
        )}
        <Stack direction="horizontal" align="center" gap={2}>
          <Button
            variant="primary"
            size="sm"
            isLoading={saving}
            icon={form.id === null ? <Icon icon={Plus} size="sm" /> : undefined}
            label={form.id === null ? t('modelPrices.rules.create') : t('modelPrices.rules.save')}
            onClick={onSave}
          />
          {form.id !== null && (
            <Button
              variant="ghost"
              size="sm"
              isDisabled={saving}
              label={t('modelPrices.rules.cancel')}
              onClick={() => {
                onFormChange(() => emptyRuleForm())
                onErrorChange('')
              }}
            />
          )}
        </Stack>
      </Stack>
    </Card>
  )
}

export interface RuleListSectionProps {
  t: T
  search: string
  onSearchChange: (value: string) => void
  rules: ModelPriceRuleDto[]
  loading: boolean
  error: string
  deletingRuleID: number | null
  onEdit: (rule: ModelPriceRuleDto) => void
  onDelete: (ruleID: number) => void
}

export function RuleListSection({
  t,
  search,
  onSearchChange,
  rules,
  loading,
  error,
  deletingRuleID,
  onEdit,
  onDelete,
}: RuleListSectionProps) {
  return (
    <>
      <TextInput
        label={t('modelPrices.rules.searchLabel')}
        placeholder={t('modelPrices.rules.searchPlaceholder')}
        size="sm"
        value={search}
        hasClear
        startIcon={<Icon icon={Search} size="sm" />}
        onChange={onSearchChange}
      />
      {loading && (
        <Text as="p" display="block" type="supporting" color="secondary" role="status">
          {t('modelPrices.rules.loading')}
        </Text>
      )}
      {error !== '' && (
        <Text as="p" display="block" type="supporting" color="primary" role="alert">
          {error}
        </Text>
      )}
      {!loading && error === '' && rules.length === 0 && (
        <EmptyState title={t('modelPrices.rules.empty')} />
      )}
      {rules.length > 0 && (
        <Stack as="ul" direction="vertical" gap={2}>
          {rules.map((rule) => (
            <Card key={rule.id} variant="default" padding={3}>
              <Stack direction="vertical" gap={1}>
                <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
                  <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                    <Code>{rule.pattern}</Code>
                    <Badge
                      variant="neutral"
                      label={rule.channel_name || t('modelPrices.rules.allChannels')}
                    />
                    <Badge variant="info" label={`P${rule.priority}`} />
                  </Stack>
                  <Stack direction="horizontal" align="center" gap={2}>
                    <Button
                      variant="secondary"
                      size="sm"
                      label={t('modelPrices.rules.edit')}
                      onClick={() => onEdit(rule)}
                    />
                    <Button
                      variant="ghost"
                      size="sm"
                      isLoading={deletingRuleID === rule.id}
                      icon={<Icon icon={Trash2} size="sm" />}
                      label={t('modelPrices.rules.delete')}
                      onClick={() => onDelete(rule.id)}
                    />
                  </Stack>
                </Stack>
                <Text as="span" type="supporting" color="secondary">
                  {t('modelPrices.rules.slotSummary', {
                    input: slotText(rule.prices.input),
                    output: slotText(rule.prices.output),
                    cacheRead: slotText(rule.prices.cache_read),
                    cacheWrite: slotText(rule.prices.cache_write),
                  })}
                </Text>
              </Stack>
            </Card>
          ))}
        </Stack>
      )}
    </>
  )
}
