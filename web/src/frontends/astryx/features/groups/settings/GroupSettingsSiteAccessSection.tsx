import {
  Badge,
  Button,
  Card,
  Code,
  Grid,
  Icon,
  Link,
  Stack,
  Switch,
  Text,
  TextInput,
  Tooltip,
  useCollapsible,
} from '@astryxdesign/core'
import { ChevronDown, ChevronUp, RefreshCw } from 'lucide-react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useIntl } from 'react-intl'
import type { GroupSiteAccessDto, GroupSettingsDto } from '@shared/control/types'
import { controlQueryKeys } from '@shared/control/query-keys'
import { retryGroupSiteInfo } from '@shared/control/resources/groups'
import {
  extractSiteRootUrl,
  formatGroupRatio,
  requiresSiteRootConfirmation,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'
import { useAppServices } from '../../../app/services'
import { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'
import { InlineNotice } from '../../../components/InlineNotice'
import { monoInputStyle } from '../../../components/mono-input-style'
import { useId, type ReactNode } from 'react'

function SiteAccessFieldHeader({
  labelId,
  label,
  badges,
  action,
}: {
  labelId: string
  label: string
  badges?: ReactNode
  action?: ReactNode
}) {
  return (
    <Stack direction="horizontal" align="center" justify="between" gap={1} wrap="wrap">
      <Stack direction="horizontal" align="center" gap={1} wrap="wrap">
        <Text
          as="span"
          type="supporting"
          weight="semibold"
          color="secondary"
          id={`${labelId}-label`}
        >
          {label}
        </Text>
        {badges}
      </Stack>
      {action}
    </Stack>
  )
}

function deriveSiteAccessState(
  saved: GroupSettingsDto,
  draft: GroupSettingsDraft,
  providerUrlInvalid: boolean,
  forceConfirmation: boolean,
) {
  const root = extractSiteRootUrl(draft.provider_url ?? '')
  const dist = (draft.provider_url ?? '').split('?')[0].split('#')[0]
  const hasSubpath = /^https?:\/\/[^/]+\/.+/i.test(dist)
  const hasDistinctRoot = root !== '' && hasSubpath && !providerUrlInvalid
  const confirmation =
    (forceConfirmation || requiresSiteRootConfirmation(saved, draft)) &&
    !draft.clearSiteAccessToken &&
    !draft.siteAccessToken.trim()
  return { root, hasDistinctRoot, confirmation }
}

export function GroupSettingsSiteAccessSection({
  groupId,
  saved,
  draft,
  providerUrlInvalid,
  renderCard,
  providerPlaceholder,
  showCredentials = true,
  showConfirmation = true,
  showProvider = true,
  showStatus = true,

  access,
  disabled,
  forceConfirmation,
  onChange,
}: {
  groupId: number
  saved: GroupSettingsDto
  draft: GroupSettingsDraft
  providerUrlInvalid: boolean
  renderCard?: (header: ReactNode, provider: ReactNode, details: ReactNode) => ReactNode
  providerPlaceholder?: string
  showCredentials?: boolean
  showConfirmation?: boolean
  showProvider?: boolean
  showStatus?: boolean

  access: GroupSiteAccessDto
  disabled: boolean
  forceConfirmation: boolean
  onChange: (value: Partial<GroupSettingsDraft>) => void
}) {
  const t = useT()
  const intl = useIntl()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const providerLabelId = useId()
  const tokenLabelId = useId()
  const disclosure = useCollapsible({ isCollapsible: { defaultIsOpen: false } })
  const retry = useMutation({
    mutationFn: () => retryGroupSiteInfo(apiClient, groupId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: controlQueryKeys.groups.all }),
  })

  const { root, hasDistinctRoot, confirmation } = deriveSiteAccessState(
    saved,
    draft,
    providerUrlInvalid,
    forceConfirmation,
  )
  const snapshot = access.snapshot

  const summary = <SiteAccessSummary snapshot={snapshot} t={t} intl={intl} />
  const provider = showProvider ? (
    <ProviderField
      saved={saved}
      draft={draft}
      providerUrlInvalid={providerUrlInvalid}
      renderCard={Boolean(renderCard)}
      providerPlaceholder={providerPlaceholder}
      providerLabelId={providerLabelId}
      disclosureOpen={disclosure.isOpen}
      disclosureTriggerProps={disclosure.triggerProps}
      root={root}
      hasDistinctRoot={hasDistinctRoot}
      disabled={disabled}
      t={t}
      onChange={onChange}
    />
  ) : (
    false
  )
  const credentials = showCredentials ? (
    <CredentialFields
      access={access}
      draft={draft}
      tokenLabelId={tokenLabelId}
      disabled={disabled}
      t={t}
      onChange={onChange}
    />
  ) : (
    false
  )
  const rootConfirmation =
    showConfirmation && confirmation ? (
      <RootConfirmation
        saved={saved}
        root={root}
        draft={draft}
        disabled={disabled}
        t={t}
        onChange={onChange}
      />
    ) : (
      false
    )
  const status =
    showStatus && snapshot ? (
      <SiteAccessStatus
        snapshot={snapshot}
        renderCard={Boolean(renderCard)}
        retryPending={retry.isPending}
        t={t}
        onRetry={() => retry.mutate()}
      />
    ) : (
      false
    )

  if (renderCard) {
    return renderCard(
      <>
        <SiteAccessCardHeader
          summary={summary}
          access={access}
          disabled={disabled}
          snapshot={snapshot}
          pending={retry.isPending}
          isError={retry.isError}
          onRetry={() => retry.mutate()}
          t={t}
        />
      </>,
      provider,
      <Stack {...disclosure.regionProps} hidden={!disclosure.isOpen} gap={3}>
        {disclosure.isOpen && (
          <Stack gap={3}>
            <Grid columns={{ minWidth: 240, max: 2 }} gap={3}>
              {credentials}
            </Grid>
            {rootConfirmation}
            {status}
          </Stack>
        )}
      </Stack>,
    )
  }
  return (
    <Stack gap={3}>
      <Grid columns={{ minWidth: 220, max: 3 }} gap={3}>
        {provider}
        {credentials}
      </Grid>
      {rootConfirmation}
      {status}
    </Stack>
  )
}

function SiteAccessCardHeader({
  summary,
  access,
  disabled,
  snapshot,
  pending,
  isError,
  onRetry,
  t,
}: {
  summary: ReactNode
  access: GroupSiteAccessDto
  disabled: boolean
  snapshot: GroupSiteAccessDto['snapshot']
  pending: boolean
  isError: boolean
  onRetry: () => void
  t: ReturnType<typeof useT>
}) {
  return (
    <>
      {summary}
      <Button
        size="sm"
        variant="secondary"
        label={t('siteAccess.sync')}
        icon={<Icon icon={RefreshCw} size="sm" />}
        isLoading={pending}
        isDisabled={
          disabled ||
          !access.token_configured ||
          !access.user_id ||
          !access.site_root_url ||
          snapshot?.status === 'pending'
        }
        onClick={onRetry}
      />
      {isError && <InlineNotice tone="danger">{t('siteAccess.status.error')}</InlineNotice>}
    </>
  )
}

function SiteAccessSummary({
  snapshot,
  t,
  intl,
}: {
  snapshot: GroupSiteAccessDto['snapshot']
  t: ReturnType<typeof useT>
  intl: ReturnType<typeof useIntl>
}) {
  const syncLabel = t(`siteAccess.status.${snapshot?.status ?? 'idle'}`)
  const syncDate =
    snapshot?.status === 'ok' && snapshot.fetched_at_ms !== null
      ? intl.formatDate(snapshot.fetched_at_ms, { dateStyle: 'short', timeStyle: 'short' })
      : null
  const badgeVariant =
    snapshot?.status === 'error' ? 'error' : snapshot?.status === 'ok' ? 'success' : 'neutral'
  return (
    <Stack
      direction="horizontal"
      align="center"
      gap={2}
      wrap="wrap"
      data-slot="site-access-summary"
    >
      <Badge variant={badgeVariant} label={syncLabel} />
      {syncDate && (
        <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
          · {syncDate}
        </Text>
      )}
      <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
        · {t('siteAccess.refresh')}
      </Text>
    </Stack>
  )
}

function siteInputProps(labelId: string, label: string) {
  return { 'aria-labelledby': `${labelId}-label`, label, isLabelHidden: true, size: 'sm' } as const
}

function ProviderField({
  saved,
  draft,
  providerUrlInvalid,
  renderCard,
  providerPlaceholder,
  providerLabelId,
  disclosureOpen,
  disclosureTriggerProps,
  root,
  hasDistinctRoot,
  disabled,
  t,
  onChange,
}: {
  saved: GroupSettingsDto
  draft: GroupSettingsDraft
  providerUrlInvalid: boolean
  renderCard: boolean
  providerPlaceholder?: string
  providerLabelId: string
  disclosureOpen: boolean
  disclosureTriggerProps: ReturnType<typeof useCollapsible>['triggerProps']
  root: string
  hasDistinctRoot: boolean
  disabled: boolean
  t: ReturnType<typeof useT>
  onChange: (value: Partial<GroupSettingsDraft>) => void
}) {
  return (
    <Stack gap={1}>
      <SiteAccessFieldHeader
        labelId={providerLabelId}
        label={t('group.settings.base.providerUrl')}
        badges={
          <>
            {renderCard && (
              <Text as="span" type="supporting" color="secondary">
                {t('group.settings.base.providerOptional')}
              </Text>
            )}
            {!!saved.provider_url && (
              <Tooltip content={t('group.openProviderUrl', { url: saved.provider_url })}>
                <Link
                  as="a"
                  href={saved.provider_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  label={t('group.openProviderUrl', { url: saved.provider_url })}
                  {...({
                    title: t('group.openProviderUrl', { url: saved.provider_url }),
                  } as Record<string, unknown>)}
                >
                  <Icon icon="externalLink" size="sm" />
                </Link>
              </Tooltip>
            )}
          </>
        }
        action={
          renderCard && (
            <Button
              size="sm"
              variant="ghost"
              label={t(
                disclosureOpen ? 'siteAccess.collapseCredentials' : 'siteAccess.expandCredentials',
              )}
              icon={
                disclosureOpen ? (
                  <Icon icon={ChevronUp} size="sm" />
                ) : (
                  <Icon icon={ChevronDown} size="sm" />
                )
              }
              {...disclosureTriggerProps}
            />
          )
        }
      />
      <TextInput
        {...siteInputProps(providerLabelId, t('group.settings.base.providerUrl'))}
        type="text"
        value={draft.provider_url ?? ''}
        placeholder={providerPlaceholder}
        controlStyle={renderCard ? monoInputStyle : undefined}
        isDisabled={disabled}
        status={
          providerUrlInvalid
            ? { type: 'error', message: t('group.settings.base.providerUrlError') }
            : undefined
        }
        onChange={(value) => onChange({ provider_url: value, confirmSiteRootChange: false })}
      />
      {hasDistinctRoot && (
        <Text as="span" type="supporting" color="secondary" maxLines={1}>
          {t('siteAccess.root')} {root}
        </Text>
      )}
    </Stack>
  )
}

function CredentialFields({
  access,
  draft,
  tokenLabelId,
  disabled,
  t,
  onChange,
}: {
  access: GroupSiteAccessDto
  draft: GroupSettingsDraft
  tokenLabelId: string
  disabled: boolean
  t: ReturnType<typeof useT>
  onChange: (value: Partial<GroupSettingsDraft>) => void
}) {
  return (
    <>
      <Stack gap={1}>
        <Text as="span" type="supporting" weight="semibold" color="secondary">
          {t('siteAccess.userId')}
        </Text>
        <TextInput
          aria-labelledby={undefined}
          label={t('siteAccess.userId')}
          isLabelHidden
          size="sm"
          placeholder="New-Api-User"
          value={draft.siteUserId}
          isDisabled={disabled}
          onChange={(value) => onChange({ siteUserId: value })}
        />
      </Stack>
      <Stack gap={1}>
        <SiteAccessFieldHeader
          labelId={tokenLabelId}
          label={t('siteAccess.token')}
          badges={
            access.token_configured && (
              <Badge
                variant={draft.clearSiteAccessToken ? 'neutral' : 'success'}
                label={t(draft.clearSiteAccessToken ? 'siteAccess.clearing' : 'siteAccess.saved')}
              />
            )
          }
          action={
            access.token_configured && (
              <Button
                size="sm"
                variant="ghost"
                label={t(draft.clearSiteAccessToken ? 'siteAccess.undo' : 'siteAccess.clear')}
                isDisabled={disabled}
                onClick={() =>
                  onChange({
                    clearSiteAccessToken: !draft.clearSiteAccessToken,
                    siteAccessToken: '',
                  })
                }
              />
            )
          }
        />
        <TextInput
          {...siteInputProps(tokenLabelId, t('siteAccess.token'))}
          type="password"
          value={draft.siteAccessToken}
          isDisabled={disabled || draft.clearSiteAccessToken}
          placeholder={t('siteAccess.placeholder')}
          autoComplete="new-password"
          onChange={(value) => onChange({ siteAccessToken: value })}
        />
      </Stack>
    </>
  )
}

function RootConfirmation({
  saved,
  root,
  draft,
  disabled,
  t,
  onChange,
}: {
  saved: GroupSettingsDto
  root: string
  draft: GroupSettingsDraft
  disabled: boolean
  t: ReturnType<typeof useT>
  onChange: (value: Partial<GroupSettingsDraft>) => void
}) {
  return (
    <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
      <Code color="secondary">
        {saved.site_access.site_root_url} → {root || '—'}
      </Code>
      <Switch
        label={t('siteAccess.confirm')}
        value={draft.confirmSiteRootChange}
        isDisabled={disabled}
        onChange={(value) => onChange({ confirmSiteRootChange: value })}
      />
    </Stack>
  )
}

function SiteAccessStatus({
  snapshot,
  renderCard,
  retryPending,
  t,
  onRetry,
}: {
  snapshot: NonNullable<GroupSiteAccessDto['snapshot']>
  renderCard: boolean
  retryPending: boolean
  t: ReturnType<typeof useT>
  onRetry: () => void
}) {
  return (
    <Stack as="section" aria-label={t('siteAccess.title')} gap={2}>
      <Card variant="muted" padding={3}>
        <Grid columns={{ minWidth: 160, max: 3 }} gap={3} data-slot="site-access-ledger">
          <Stack gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('siteAccess.balance')}
            </Text>
            <Text as="span" type="body" weight="semibold">
              {snapshot.remaining_amount === null
                ? '—'
                : `${snapshot.currency_symbol}${snapshot.remaining_amount.toFixed(2)}`}
            </Text>
          </Stack>
          <Stack gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('siteAccess.apiKeyGroup')}
            </Text>
            <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
              <Tooltip content={snapshot.effective_group ?? ''}>
                <Text
                  as="span"
                  type="supporting"
                  maxLines={1}
                  tabIndex={snapshot.effective_group ? 0 : undefined}
                >
                  {snapshot.effective_group || '—'}
                </Text>
              </Tooltip>
              {snapshot.group_ratio !== null && (
                <Badge
                  variant="neutral"
                  label={`${formatGroupRatio(snapshot.group_ratio)}×`}
                  aria-label={`${t('siteAccess.ratioLabel')} ${formatGroupRatio(snapshot.group_ratio)}`}
                />
              )}
            </Stack>
          </Stack>
          <Stack gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('siteAccess.announcements')}
            </Text>
            {snapshot.announcement_count > 0 ? (
              <RouteLink
                to={`/announcements?site=${encodeURIComponent(snapshot.site_root_url)}`}
                aria-label={`${t('siteAccess.announcements')}: ${snapshot.announcement_count}`}
              >
                <Stack direction="horizontal" align="center" gap={1}>
                  <Text as="span" type="body" weight="semibold">
                    {snapshot.announcement_count}
                  </Text>
                  <Icon icon="chevronRight" size="sm" />
                </Stack>
              </RouteLink>
            ) : (
              <Text as="span" type="supporting" color="secondary">
                0
              </Text>
            )}
          </Stack>
        </Grid>
      </Card>
      {snapshot.status === 'error' && (
        <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
          <InlineNotice tone="warning">
            {snapshot.last_error || t('siteAccess.failureHelp')}
          </InlineNotice>
          {!renderCard && (
            <Button
              size="sm"
              variant="secondary"
              label={t('siteAccess.retry')}
              isLoading={retryPending}
              onClick={onRetry}
            />
          )}
        </Stack>
      )}
    </Stack>
  )
}
