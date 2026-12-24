import {
  Banner,
  Button,
  Card,
  CheckboxInput,
  Code,
  Dialog,
  DialogHeader,
  Divider,
  Layout,
  LayoutContent,
  LayoutFooter,
  Stack,
  StackItem,
  Text,
} from '@astryxdesign/core'
import { useEffect, useId, useRef, useState } from 'react'
import { useIntl } from 'react-intl'

import { submitCostLimitReset } from './accessKeyDialogRequests'
import type { AccessKeyCostLimitRuleDto, AccessKeyDto } from '@shared/control/types'
import { RequestCancelledError } from '@shared/http/errors'
import { formatUSD } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

export function AccessKeyCostLimitResetDialog({
  keyRecord,
  open,
  onOpenChange,
  onReset,
}: {
  keyRecord: AccessKeyDto
  open: boolean
  onOpenChange: (open: boolean) => void
  onReset: (name: string) => void
}) {
  const t = useT()
  const intl = useIntl()
  const { apiClient } = useAppServices()
  const [pending, setPending] = useState(false)
  const [failed, setFailed] = useState(false)
  const [selectedRuleIDs, setSelectedRuleIDs] = useState<ReadonlySet<number>>(new Set())
  const ruleListRef = useRef<HTMLDivElement>(null)
  const ruleIdPrefix = useId()
  const requestRef = useRef<AbortController | undefined>(undefined)
  const [wasOpen, setWasOpen] = useState(open)

  const selectedCount = selectedRuleIDs.size

  function periodLabel(seconds: number): string {
    if (seconds % 86_400 === 0) {
      return t('accessKeys.reset.periodDays', { count: seconds / 86_400 })
    }
    if (seconds % 3_600 === 0) {
      return t('accessKeys.reset.periodHours', { count: seconds / 3_600 })
    }
    if (seconds % 60 === 0) {
      return t('accessKeys.reset.periodMinutes', { count: seconds / 60 })
    }
    return t('accessKeys.reset.periodSeconds', { count: seconds })
  }

  function ruleLabel(rule: AccessKeyCostLimitRuleDto): string {
    return rule.kind === 'total'
      ? t('accessKeys.reset.total')
      : t('accessKeys.reset.periodic', { period: periodLabel(rule.period_seconds) })
  }

  function setRuleSelected(ruleID: number, selected: boolean): void {
    const next = new Set(selectedRuleIDs)
    if (selected) next.add(ruleID)
    else next.delete(ruleID)
    setSelectedRuleIDs(next)
  }

  function requestOpenChange(value: boolean): void {
    if (!value && pending) return
    onOpenChange(value)
  }

  if (wasOpen !== open) {
    setWasOpen(open)
    if (open) {
      setSelectedRuleIDs(new Set(keyRecord.cost_limit_rules.map(({ id }) => id)))
    } else {
      setSelectedRuleIDs(new Set())
    }
    setFailed(false)
  }

  useEffect(() => {
    if (open) return
    requestRef.current?.abort()
    requestRef.current = undefined
  }, [open])

  useEffect(() => {
    if (!open) return
    const frame = requestAnimationFrame(() => {
      ruleListRef.current?.querySelector<HTMLInputElement>('input[type="checkbox"]')?.focus()
    })
    return () => cancelAnimationFrame(frame)
  }, [open])

  useEffect(
    () => () => {
      requestRef.current?.abort()
      requestRef.current = undefined
    },
    [],
  )

  function confirmReset(): Promise<void> {
    if (selectedCount === 0 || pending) return Promise.resolve()
    setPending(true)
    setFailed(false)
    const controller = new AbortController()
    requestRef.current = controller
    return submitCostLimitReset(apiClient, keyRecord.id, [...selectedRuleIDs], controller.signal)
      .then(() => {
        if (requestRef.current !== controller) return
        setSelectedRuleIDs(new Set())
        onOpenChange(false)
        onReset(keyRecord.name)
      })
      .catch((error: unknown) => {
        if (
          requestRef.current === controller &&
          !controller.signal.aborted &&
          !(error instanceof RequestCancelledError)
        ) {
          setFailed(true)
        }
      })
      .finally(() => {
        if (requestRef.current === controller) requestRef.current = undefined
        setPending(false)
      })
  }

  return (
    <Dialog isOpen={open} onOpenChange={requestOpenChange} width={440}>
      <Layout
        header={
          <DialogHeader
            title={t('accessKeys.reset.title')}
            subtitle={t('accessKeys.reset.description', { name: keyRecord.name })}
            onOpenChange={requestOpenChange}
            hasDivider
          />
        }
        content={
          <LayoutContent>
            <Stack gap={3}>
              <Card padding={0}>
                <Stack ref={ruleListRef} gap={0}>
                  {keyRecord.cost_limit_rules.map((rule, index) => {
                    const id = `${ruleIdPrefix}-${rule.id}`
                    const nameId = `${id}-name`
                    const amountId = `${id}-amount`
                    const label = ruleLabel(rule)
                    const selected = selectedRuleIDs.has(rule.id)
                    return (
                      <Stack key={rule.id} gap={0}>
                        {index > 0 && <Divider />}
                        <Card variant={selected ? 'muted' : 'transparent'} padding={2}>
                          <Stack direction="horizontal" align="center" gap={3}>
                            <CheckboxInput
                              id={id}
                              label={label}
                              isLabelHidden
                              aria-labelledby={nameId}
                              aria-describedby={amountId}
                              size="sm"
                              value={selected}
                              isDisabled={pending}
                              onChange={(checked) => setRuleSelected(rule.id, checked)}
                            />
                            <StackItem size="fill">
                              <label htmlFor={id}>
                                <Stack
                                  direction="horizontal"
                                  align="center"
                                  justify="between"
                                  gap={3}
                                >
                                  <strong id={nameId}>
                                    <Text as="span" type="body" weight="semibold">
                                      {label}
                                    </Text>
                                  </strong>
                                  <Code id={amountId} color="secondary">
                                    {formatUSD(rule.limit_usd, intl.locale)}
                                  </Code>
                                </Stack>
                              </label>
                            </StackItem>
                          </Stack>
                        </Card>
                      </Stack>
                    )
                  })}
                </Stack>
              </Card>
              <Banner status="warning" role="status" title={t('accessKeys.reset.impact')} />
              {failed && (
                <Banner status="error" role="alert" title={t('accessKeys.reset.failed')} />
              )}
            </Stack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <Button
              variant="secondary"
              size="sm"
              isDisabled={pending}
              label={t('common.cancel')}
              onClick={() => requestOpenChange(false)}
            />
            <Button
              variant="primary"
              size="sm"
              isLoading={pending}
              isDisabled={selectedCount === 0}
              label={t('accessKeys.reset.confirm', { count: selectedCount })}
              onClick={() => void confirmReset()}
            />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}
