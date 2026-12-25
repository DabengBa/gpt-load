import {
  Badge,
  Card,
  Code,
  Divider,
  Grid,
  Heading,
  Icon,
  ProgressBar,
  Stack,
  Text,
  Tooltip,
} from '@astryxdesign/core'
import { Gauge, KeyRound, LockKeyhole } from 'lucide-react'
import { useIntl } from 'react-intl'

import type {
  AccessKeyCollectionItemDto,
  AccessKeyCostLimitRuleStatusDto,
} from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import { formatInteger, formatLocalInstant, formatUSD } from '@shared/lib/format'
import { quotaProgressTone } from '@shared/lib/quota-progress'

import { useT } from '../../app/i18n'
import { CostLimitWindowTime } from '@app/features/access-keys/CostLimitWindowTime'

const quotaProgressVariants = {
  success: 'success',
  warning: 'warning',
  danger: 'error',
} as const

function remainingPercent(rule: AccessKeyCostLimitRuleStatusDto): number {
  if (rule.status === 'inactive') return 100
  const limit = Number(rule.limit_usd)
  const remaining = Number(rule.remaining_usd)
  if (!Number.isFinite(limit) || !Number.isFinite(remaining) || limit <= 0) return 0
  return Math.round(Math.max(0, Math.min(100, (remaining / limit) * 100)))
}

const ruleStateVariants = {
  available: 'success',
  inactive: 'neutral',
  exhausted: 'error',
} as const

export function CurrentAccessKeyCard({ keyRecord }: { keyRecord: AccessKeyCollectionItemDto }) {
  const intl = useIntl()
  const t = useT()

  const rpm =
    keyRecord.rpm_limit === 0
      ? t('home.ledger.currentAccessKey.unlimited')
      : t('home.ledger.currentAccessKey.rpmValue', {
          count: formatInteger(keyRecord.rpm_limit, intl.locale),
        })
  const protocols =
    keyRecord.filters.protocols.length === 0
      ? t('home.ledger.currentAccessKey.allProtocols')
      : keyRecord.filters.protocols.join(', ')
  const groups =
    keyRecord.filters.groups.length === 0
      ? t('home.ledger.currentAccessKey.allGroups')
      : keyRecord.filters.groups.map((id) => `#${id}`).join(', ')
  const models =
    keyRecord.filters.models.length === 0
      ? t('home.ledger.currentAccessKey.allModels')
      : keyRecord.filters.models.join(', ')
  const costLimits = keyRecord.cost_limit_status

  return (
    <Card padding={4}>
      <Stack as="section" direction="vertical" gap={4} aria-labelledby="current-access-key-title">
        <Stack
          as="header"
          direction="horizontal"
          align="center"
          justify="between"
          gap={4}
          wrap="wrap"
        >
          <Stack direction="horizontal" align="center" gap={3}>
            <Icon icon={KeyRound} size="sm" />
            <Stack direction="vertical" gap={1}>
              <Text as="p" type="supporting" color="secondary" display="block">
                {t('home.ledger.currentAccessKey.eyebrow')}
              </Text>
              <Heading level={2} id="current-access-key-title">
                {keyRecord.name}
              </Heading>
            </Stack>
          </Stack>
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            <Badge variant="success" label={t('home.ledger.currentAccessKey.active')} />
            <Code>{keyRecord.masked_key}</Code>
          </Stack>
        </Stack>

        <Stack direction="horizontal" align="center" gap={2}>
          <Icon icon={LockKeyhole} size="sm" />
          <Text as="span" type="supporting" color="secondary">
            {t('home.ledger.currentAccessKey.readOnly')}
          </Text>
        </Stack>

        <Grid columns={{ minWidth: 160 }} gap={3}>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('home.ledger.currentAccessKey.rpm')}
            </Text>
            <Code>{rpm}</Code>
          </Stack>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('home.ledger.currentAccessKey.protocols')}
            </Text>
            <Tooltip content={protocols}>
              <Text as="span" type="supporting">
                {protocols}
              </Text>
            </Tooltip>
          </Stack>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('home.ledger.currentAccessKey.groups')}
            </Text>
            <Tooltip content={groups}>
              <Text as="span" type="supporting">
                {groups}
              </Text>
            </Tooltip>
          </Stack>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('home.ledger.currentAccessKey.models')}
            </Text>
            <Tooltip content={models}>
              <Text as="span" type="supporting">
                {models}
              </Text>
            </Tooltip>
          </Stack>
          <Stack direction="vertical" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('home.ledger.currentAccessKey.lastRequest')}
            </Text>
            <Text as="span" type="supporting">
              {keyRecord.last_request_at_ms !== null ? (
                <time dateTime={new Date(keyRecord.last_request_at_ms).toISOString()}>
                  {formatLocalInstant(keyRecord.last_request_at_ms, intl.locale)}
                </time>
              ) : (
                t('home.ledger.currentAccessKey.neverRequested')
              )}
            </Text>
          </Stack>
        </Grid>

        <CurrentAccessKeyCostLimits costLimits={costLimits} />
      </Stack>
    </Card>
  )
}

function CurrentAccessKeyCostLimits({
  costLimits,
}: {
  costLimits: AccessKeyCollectionItemDto['cost_limit_status']
}) {
  const t = useT()
  const intl = useIntl()

  function periodLabel(seconds: number): string {
    if (seconds % 86_400 === 0) {
      return t('home.ledger.currentAccessKey.costLimits.periodDays', {
        count: seconds / 86_400,
      })
    }
    if (seconds % 3_600 === 0) {
      return t('home.ledger.currentAccessKey.costLimits.periodHours', {
        count: seconds / 3_600,
      })
    }
    if (seconds % 60 === 0) {
      return t('home.ledger.currentAccessKey.costLimits.periodMinutes', {
        count: seconds / 60,
      })
    }
    return t('home.ledger.currentAccessKey.costLimits.periodSeconds', { count: seconds })
  }

  function ruleLabel(kind: 'total' | 'periodic', periodSeconds: number): string {
    return kind === 'total'
      ? t('home.ledger.currentAccessKey.costLimits.total')
      : t('home.ledger.currentAccessKey.costLimits.periodic', {
          period: periodLabel(periodSeconds),
        })
  }

  function ruleUsageLabel(rule: AccessKeyCostLimitRuleStatusDto): string {
    return t('home.ledger.currentAccessKey.costLimits.usage', {
      used: formatUSD(rule.used_usd, intl.locale),
      reserved: formatUSD(rule.reserved_usd, intl.locale),
      limit: formatUSD(rule.limit_usd, intl.locale),
      remaining: formatUSD(rule.remaining_usd, intl.locale),
    })
  }

  function ruleTone(rule: AccessKeyCostLimitRuleStatusDto): 'success' | 'warning' | 'danger' {
    return quotaProgressTone(remainingPercent(rule), rule.status === 'exhausted')
  }

  return (
    costLimits !== null &&
    costLimits.rules.length > 0 && (
      <>
        <Divider />
        <Stack as="section" direction="vertical" gap={3} aria-labelledby="cost-limits-title">
          <Stack
            as="header"
            direction="horizontal"
            align="center"
            justify="between"
            gap={3}
            wrap="wrap"
          >
            <Stack direction="horizontal" align="center" gap={2}>
              <Icon icon={Gauge} size="sm" />
              <Heading level={3} id="cost-limits-title">
                {t('home.ledger.currentAccessKey.costLimits.title')}
              </Heading>
            </Stack>
            <Badge
              variant={costLimits.allowed ? 'success' : 'error'}
              label={t(
                costLimits.allowed
                  ? 'home.ledger.currentAccessKey.costLimits.available'
                  : 'home.ledger.currentAccessKey.costLimits.blocked',
              )}
            />
          </Stack>

          <Grid columns={{ minWidth: 280 }} gap={3}>
            {costLimits.rules.map((rule) => {
              const tone = ruleTone(rule)
              const percent = remainingPercent(rule)
              const label = ruleLabel(rule.kind, rule.period_seconds)
              const usage = ruleUsageLabel(rule)
              return (
                <Card key={rule.id} padding={3}>
                  <Stack as="article" direction="vertical" gap={2}>
                    <Stack direction="horizontal" align="center" justify="between" gap={2}>
                      <strong>{label}</strong>
                      <Badge
                        variant={ruleStateVariants[rule.status]}
                        label={t(`accessKeys.costLimits.status.${rule.status}` as MessageId)}
                      />
                    </Stack>
                    <Stack direction="vertical" gap={1} data-quota-tone={tone}>
                      <Stack direction="horizontal" align="center" justify="between" gap={2}>
                        <Tooltip content={usage}>
                          <Text as="span" type="supporting" color="secondary">
                            {usage}
                          </Text>
                        </Tooltip>
                        <Text as="span" type="supporting" textWrap="nowrap">
                          <strong>{intl.formatNumber(percent)}%</strong>
                        </Text>
                      </Stack>
                      <ProgressBar
                        value={percent}
                        variant={quotaProgressVariants[tone]}
                        label={label}
                        formatValueLabel={() =>
                          t('accessKeys.costLimits.remainingPercent', {
                            value: intl.formatNumber(percent),
                          })
                        }
                        isLabelHidden
                      />
                    </Stack>
                    <Stack direction="horizontal" align="center" gap={1} wrap="wrap">
                      {rule.kind === 'periodic' ? (
                        <Text as="span" type="supporting" color="secondary">
                          {t(
                            rule.status === 'inactive'
                              ? 'home.ledger.currentAccessKey.costLimits.previewEndsAt'
                              : rule.status === 'exhausted'
                                ? 'home.ledger.currentAccessKey.costLimits.availableAgain'
                                : 'home.ledger.currentAccessKey.costLimits.resetsAt',
                          )}{' '}
                          <CostLimitWindowTime rule={rule} />
                        </Text>
                      ) : (
                        rule.status === 'exhausted' && (
                          <Text as="span" type="supporting" color="secondary">
                            {t('home.ledger.currentAccessKey.costLimits.notAutomatic')}
                          </Text>
                        )
                      )}
                    </Stack>
                  </Stack>
                </Card>
              )
            })}
          </Grid>
        </Stack>
      </>
    )
  )
}
