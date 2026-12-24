import {
  Button,
  Icon,
  Link,
  Switch,
  TextInput,
  Tooltip,
  useCollapsible,
  HStack,
  Stack,
  Text,
  VStack,
} from '@astryxdesign/core'
import { ChevronDown, ChevronUp, RefreshCw } from 'lucide-react'
import * as stylex from '@stylexjs/stylex'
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
import { useId, type ReactNode } from 'react'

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
      <Text
        as="div"
        type="inherit"
        display="block"
        {...disclosure.regionProps}
        hidden={!disclosure.isOpen}
        xstyle={styles.disclosureRegion}
      >
        {disclosure.isOpen && (
          <Stack xstyle={styles.section}>
            <Stack xstyle={styles.credentialsGrid}>{credentials}</Stack>
            {rootConfirmation}
            {status}
          </Stack>
        )}
      </Text>,
    )
  }
  return (
    <Stack xstyle={styles.section}>
      <Stack xstyle={styles.grid}>
        {provider}
        {credentials}
      </Stack>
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
      {isError && (
        <Text as="span" type="inherit" role="alert">
          {t('siteAccess.status.error')}
        </Text>
      )}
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
  return (
    <Text as="span" type="inherit" xstyle={styles.syncSummary} data-slot="site-access-summary">
      <Stack
        as="span"
        xstyle={[
          styles.syncDot,
          snapshot?.status === 'error' && styles.errorDot,
          snapshot?.status !== 'ok' && snapshot?.status !== 'error' && styles.neutralDot,
        ]}
        aria-hidden="true"
      />
      <Text as="span" type="inherit">
        {syncLabel}
      </Text>
      {syncDate && (
        <Text as="span" type="inherit" xstyle={styles.syncDate}>
          · {syncDate}
        </Text>
      )}
      <Text as="span" type="inherit" xstyle={styles.summaryDivider}>
        ·
      </Text>
      <Text as="span" type="inherit">
        {t('siteAccess.refresh')}
      </Text>
    </Text>
  )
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
    <VStack xstyle={[styles.siteField, renderCard && styles.cardField]}>
      <Text
        as="span"
        type="inherit"
        xstyle={[styles.labelRow, renderCard && styles.providerLabelRow]}
      >
        <Text as="span" type="inherit" xstyle={styles.fieldLabel} id={`${providerLabelId}-label`}>
          {t('group.settings.base.providerUrl')}
        </Text>
        {renderCard && (
          <Text as="span" type="inherit" xstyle={styles.optional}>
            {t('group.settings.base.providerOptional')}
          </Text>
        )}
        {!!saved.provider_url && (
          <Tooltip content={t('group.openProviderUrl', { url: saved.provider_url })}>
            <Link
              href={saved.provider_url}
              target="_blank"
              rel="noopener noreferrer"
              label={t('group.openProviderUrl', { url: saved.provider_url })}
              xstyle={styles.providerLink}
            >
              <Icon icon="externalLink" size="sm" />
            </Link>
          </Tooltip>
        )}
        {renderCard && (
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
            xstyle={styles.disclosure}
            {...disclosureTriggerProps}
          />
        )}
      </Text>
      <TextInput
        aria-labelledby={`${providerLabelId}-label`}
        label={t('group.settings.base.providerUrl')}
        isLabelHidden
        type="text"
        value={draft.provider_url ?? ''}
        placeholder={providerPlaceholder}
        controlXstyle={renderCard ? styles.providerControl : undefined}
        isDisabled={disabled}
        status={
          providerUrlInvalid
            ? { type: 'error', message: t('group.settings.base.providerUrlError') }
            : undefined
        }
        onChange={(value) => onChange({ provider_url: value, confirmSiteRootChange: false })}
      />
      {hasDistinctRoot && (
        <Text as="span" type="inherit" maxLines={1} xstyle={styles.rootText}>
          {t('siteAccess.root')} {root}
        </Text>
      )}
    </VStack>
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
      <VStack xstyle={styles.siteField}>
        <Text as="span" type="inherit" xstyle={styles.labelRow}>
          <Text as="span" type="inherit" xstyle={styles.fieldLabel}>
            {t('siteAccess.userId')}
          </Text>
        </Text>
        <TextInput
          aria-labelledby={undefined}
          label={t('siteAccess.userId')}
          isLabelHidden
          placeholder="New-Api-User"
          value={draft.siteUserId}
          isDisabled={disabled}
          onChange={(value) => onChange({ siteUserId: value })}
        />
      </VStack>
      <VStack xstyle={styles.tokenField}>
        <Text as="span" type="inherit" xstyle={styles.labelRow}>
          <Text as="span" type="inherit" xstyle={styles.fieldLabel} id={`${tokenLabelId}-label`}>
            {t('siteAccess.token')}
          </Text>
          {access.token_configured && (
            <Text
              as="span"
              type="inherit"
              xstyle={[
                styles.savedIndicator,
                draft.clearSiteAccessToken && styles.clearingIndicator,
              ]}
            >
              <Stack
                as="span"
                xstyle={[styles.savedDot, draft.clearSiteAccessToken && styles.clearingDot]}
                aria-hidden="true"
              />
              {t(draft.clearSiteAccessToken ? 'siteAccess.clearing' : 'siteAccess.saved')}
            </Text>
          )}
          {access.token_configured && (
            <Button
              size="sm"
              variant="ghost"
              label={t(draft.clearSiteAccessToken ? 'siteAccess.undo' : 'siteAccess.clear')}
              isDisabled={disabled}
              xstyle={styles.tokenButton}
              onClick={() =>
                onChange({ clearSiteAccessToken: !draft.clearSiteAccessToken, siteAccessToken: '' })
              }
            />
          )}
        </Text>
        <TextInput
          aria-labelledby={`${tokenLabelId}-label`}
          label={t('siteAccess.token')}
          isLabelHidden
          type="password"
          value={draft.siteAccessToken}
          isDisabled={disabled || draft.clearSiteAccessToken}
          placeholder={t('siteAccess.placeholder')}
          autoComplete="new-password"
          onChange={(value) => onChange({ siteAccessToken: value })}
        />
      </VStack>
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
    <HStack xstyle={styles.confirm}>
      <Text as="span" type="inherit">
        {saved.site_access.site_root_url} → {root || '—'}
      </Text>
      <Switch
        label={t('siteAccess.confirm')}
        value={draft.confirmSiteRootChange}
        isDisabled={disabled}
        onChange={(value) => onChange({ confirmSiteRootChange: value })}
      />
    </HStack>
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
    <section aria-label={t('siteAccess.title')} {...stylex.props(styles.statusPanel)}>
      <Stack data-slot="site-access-ledger" xstyle={styles.ledger}>
        <Stack xstyle={styles.statusItem}>
          <Text as="span" type="inherit" xstyle={styles.statusLabel}>
            {t('siteAccess.balance')}
          </Text>
          <Text as="span" type="inherit" xstyle={styles.balanceValue}>
            {snapshot.remaining_amount === null
              ? '—'
              : `${snapshot.currency_symbol}${snapshot.remaining_amount.toFixed(2)}`}
          </Text>
        </Stack>
        <Stack xstyle={styles.groupItem}>
          <Text as="span" type="inherit" xstyle={styles.statusLabel}>
            {t('siteAccess.apiKeyGroup')}
          </Text>
          <HStack xstyle={styles.groupRow}>
            <Tooltip content={snapshot.effective_group ?? ''}>
              <Text
                as="span"
                type="inherit"
                xstyle={styles.effectiveGroup}
                tabIndex={snapshot.effective_group ? 0 : undefined}
              >
                {snapshot.effective_group || '—'}
              </Text>
            </Tooltip>
            {snapshot.group_ratio !== null && (
              <Text
                as="span"
                type="inherit"
                xstyle={styles.ratioChip}
                aria-label={`${t('siteAccess.ratioLabel')} ${formatGroupRatio(snapshot.group_ratio)}`}
              >
                {formatGroupRatio(snapshot.group_ratio)}×
              </Text>
            )}
          </HStack>
        </Stack>
        <Stack xstyle={styles.statusItem}>
          <Text as="span" type="inherit" xstyle={styles.statusLabel}>
            {t('siteAccess.announcements')}
          </Text>
          {snapshot.announcement_count > 0 ? (
            <RouteLink
              to={`/announcements?site=${encodeURIComponent(snapshot.site_root_url)}`}
              {...stylex.props(styles.announcementLink)}
              aria-label={`${t('siteAccess.announcements')}: ${snapshot.announcement_count}`}
            >
              {snapshot.announcement_count}
              <Icon icon="chevronRight" size="sm" />
            </RouteLink>
          ) : (
            <Text as="span" type="inherit" xstyle={styles.zeroValue}>
              0
            </Text>
          )}
        </Stack>
      </Stack>
      {snapshot.status === 'error' && (
        <HStack xstyle={styles.errorRow}>
          <Text as="span" type="inherit" xstyle={styles.failureHelp}>
            {snapshot.last_error || t('siteAccess.failureHelp')}
          </Text>
          {!renderCard && (
            <Button
              size="sm"
              variant="secondary"
              label={t('siteAccess.retry')}
              isLoading={retryPending}
              onClick={onRetry}
            />
          )}
        </HStack>
      )}
    </section>
  )
}

const styles = stylex.create({
  section: {
    display: 'grid',
    gridColumn: '1 / -1',
    gap: 'var(--space-3)',
    minWidth: 0,
  },
  grid: {
    display: 'grid',
    gridTemplateColumns: {
      default: '5fr 3fr 4fr',
      '@media (max-width: 800px)': 'minmax(0, 1fr)',
    },
    columnGap: 'var(--space-3)',
    rowGap: 'var(--space-3)',
    alignItems: 'start',
    minWidth: 0,
  },
  siteField: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'stretch',
    gap: 0,
    minWidth: 0,
  },
  tokenField: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'stretch',
    gap: 0,
    minWidth: 0,
  },
  cardField: {
    gap: 'var(--space-1)',
  },
  labelRow: {
    display: 'flex',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'flex-start',
    flexWrap: 'nowrap',
    gap: 'var(--space-1)',
    minHeight: 30,
    minWidth: 0,
    // Match the visible typography Field uses so multi-field rows stay aligned.
    fontSize: 'var(--text-sm)',
    lineHeight: 1.2,
  },
  fieldLabel: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    fontWeight: 560,
    lineHeight: 1.2,
    whiteSpace: 'nowrap',
  },
  providerLabelRow: {
    flexWrap: 'wrap',
  },
  optional: {
    color: 'var(--color-text-faint)',
  },
  providerLink: {
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    width: 24,
    height: 24,
    flexShrink: 0,
    borderRadius: 'var(--radius-inner)',
    color: {
      default: 'var(--color-text-muted)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text-primary)' },
    },
    textDecoration: 'none',
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
  },
  rootText: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
  },
  syncSummary: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-1)',
    flexWrap: 'wrap',
    padding: 'var(--space-1) var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-surface-raised)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    whiteSpace: 'nowrap',
  },
  syncDot: {
    display: 'inline-block',
    width: 7,
    height: 7,
    flexShrink: 0,
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-success)',
  },
  errorDot: {
    backgroundColor: 'var(--color-danger)',
  },
  neutralDot: {
    backgroundColor: 'var(--color-text-faint)',
  },
  syncDate: {
    color: 'var(--color-text-faint)',
  },
  summaryDivider: {
    color: 'var(--color-text-faint)',
  },
  disclosure: {
    marginInlineStart: 'auto',
  },
  disclosureRegion: {
    gridColumn: '1 / -1',
    minWidth: 0,
  },
  credentialsGrid: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      '@media (max-width: 800px)': 'minmax(0, 1fr)',
    },
    gap: 'var(--space-3)',
  },
  providerControl: {
    fontFamily: 'var(--font-mono)',
    minHeight: 'var(--touch-target)',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  savedIndicator: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    color: 'var(--color-success)',
    fontSize: 'var(--text-sm)',
    whiteSpace: 'nowrap',
  },
  clearingIndicator: {
    color: 'var(--color-text-muted)',
  },
  savedDot: {
    width: 6,
    height: 6,
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-success)',
  },
  clearingDot: {
    backgroundColor: 'var(--color-text-faint)',
  },
  tokenButton: {
    color: {
      default: 'var(--color-text-muted)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-danger)' },
    },
    marginLeft: 'auto',
    flexShrink: 0,
  },
  confirm: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    flexWrap: 'wrap',
    overflowWrap: 'anywhere',
  },
  statusPanel: {
    display: 'grid',
    gridColumn: '1 / -1',
    gap: 'var(--space-2)',
    minWidth: 0,
  },
  ledger: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(140px, 160px) minmax(0, 1fr) minmax(140px, 160px)',
      '@media (max-width: 800px)': 'minmax(0, 1fr)',
    },
    columnGap: 'var(--space-3)',
    rowGap: 'var(--space-3)',
    alignItems: 'start',
    padding: 'var(--space-3)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    borderLeftWidth: 0,
    borderRightWidth: 0,
    borderTopWidth: 0,
  },
  statusItem: {
    display: 'grid',
    gap: 4,
    minWidth: 0,
  },
  groupItem: {
    display: 'grid',
    gap: 4,
    minWidth: 0,
    borderLeftWidth: { default: 1, '@media (max-width: 800px)': 0 },
    borderLeftStyle: { default: 'solid', '@media (max-width: 800px)': 'none' },
    borderLeftColor: {
      default: 'var(--color-border-subtle)',
      '@media (max-width: 800px)': 'transparent',
    },
    paddingLeft: { default: 'var(--space-3)', '@media (max-width: 800px)': 0 },
  },
  statusLabel: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    lineHeight: 1.2,
  },
  balanceValue: {
    color: 'var(--color-text-primary)',
    fontSize: 'var(--text-body)',
    fontWeight: 600,
    fontVariantNumeric: 'tabular-nums',
    lineHeight: 1.2,
  },
  groupRow: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    minWidth: 0,
    minHeight: 20,
  },
  effectiveGroup: {
    maxWidth: 220,
    minWidth: 0,
    color: 'var(--color-text-primary)',
    fontSize: 'var(--text-sm)',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  ratioChip: {
    display: 'inline-flex',
    alignItems: 'center',
    flexShrink: 0,
    padding: '2px 8px',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-surface-raised)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-xs)',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
  },
  announcementLink: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    color: 'var(--color-accent)',
    fontSize: 'var(--text-sm)',
    fontWeight: 600,
    fontVariantNumeric: 'tabular-nums',
  },
  zeroValue: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    fontVariantNumeric: 'tabular-nums',
  },
  errorRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    flexWrap: 'wrap',
  },
  failureHelp: { color: 'var(--color-warning)', fontSize: 'var(--text-sm)' },
})
