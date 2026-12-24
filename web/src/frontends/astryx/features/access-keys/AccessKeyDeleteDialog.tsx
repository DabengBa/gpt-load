import * as stylex from '@stylexjs/stylex'
import { Banner, Button, Dialog, DialogHeader, Layout, LayoutContent, LayoutFooter, TextInput, Text } from '@astryxdesign/core'
import { useEffect, useRef, useState } from 'react'

import { submitDelete } from './accessKeyDialogRequests'
import type { AccessKeyDto } from '@shared/control/types'
import { RequestCancelledError } from '@shared/http/errors'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

const styles = stylex.create({
  body: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  summary: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 9,
    paddingInline: 10,
  },
  summaryName: {
    fontSize: 'var(--text-sm)',
  },
  summaryKey: {
    minWidth: 0,
    color: 'var(--color-code)',
    fontSize: 'var(--text-label-xs)',
    overflowWrap: 'anywhere',
  },
})

/**
 * Typed-confirmation delete — the Astryx counterpart of classic
 * AccessKeyDeleteDialog. `open` is controlled by the caller (the classic
 * trigger slot inverts to a plain button in the row actions).
 */
export function AccessKeyDeleteDialog({
  keyRecord,
  total,
  open,
  onOpenChange,
  onDeleted,
}: {
  keyRecord: AccessKeyDto
  total: number
  open: boolean
  onOpenChange: (open: boolean) => void
  onDeleted: (name: string) => void
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const [typedName, setTypedName] = useState('')
  const [pending, setPending] = useState(false)
  const [failed, setFailed] = useState(false)
  const controllerRef = useRef<AbortController | null>(null)
  const nameInputRef = useRef<HTMLInputElement | null>(null)

  const confirmed = typedName === keyRecord.name

  const setDialogOpen = (value: boolean) => {
    if (!value && pending) return
    if (!value) {
      controllerRef.current?.abort()
      controllerRef.current = null
      setFailed(false)
      setTypedName('')
    }
    onOpenChange(value)
  }

  // Classic awaits two nextTicks before focusing the confirmation input — the
  // rAF lands after the <dialog> mounts and its own focus-on-open settles.
  useEffect(() => {
    if (!open) return
    const frame = requestAnimationFrame(() => nameInputRef.current?.focus())
    return () => cancelAnimationFrame(frame)
  }, [open])

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )

  const confirmDelete = () => {
    if (!confirmed || pending) return Promise.resolve()
    setPending(true)
    setFailed(false)
    const controller = new AbortController()
    controllerRef.current = controller
    return submitDelete(apiClient, keyRecord.id, controller.signal)
      .then(() => {
        onOpenChange(false)
        setTypedName('')
        onDeleted(keyRecord.name)
      })
      .catch((error: unknown) => {
        if (!(error instanceof RequestCancelledError)) setFailed(true)
      })
      .finally(() => {
        if (controllerRef.current === controller) controllerRef.current = null
        setPending(false)
      })
  }

  return (
    <Dialog isOpen={open} onOpenChange={setDialogOpen} width={440}>
      <Layout
        header={
          <DialogHeader
            title={t('accessKeys.delete.title')}
            subtitle={t('accessKeys.delete.description', { name: keyRecord.name })}
            onOpenChange={setDialogOpen}
            hasDivider
          />
        }
        content={
          <LayoutContent isScrollable>
            <Text as="div" type="inherit" display="block" xstyle={styles.body}>
              <Text as="div" type="inherit" display="block" xstyle={styles.summary}>
                <strong {...stylex.props(styles.summaryName)}>{keyRecord.name}</strong>
                <code {...stylex.props(styles.summaryKey)}>{keyRecord.masked_key}</code>
              </Text>
              {total === 1 && (
                <Banner status="warning" title={t('accessKeys.delete.lastWarning')} />
              )}
              <Banner status="warning" title={t('accessKeys.delete.impact')} />
              <TextInput
                ref={nameInputRef}
                label={t('accessKeys.delete.typeName', { name: keyRecord.name })}
                value={typedName}
                onChange={setTypedName}
                isDisabled={pending}
                autoComplete="off"
                hasAutoCorrect={false}
                hasSpellCheck={false}
              />
              {failed && <Banner status="error" title={t('accessKeys.delete.failed')} />}
            </Text>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <Button
              variant="secondary"
              label={t('common.cancel')}
              isDisabled={pending}
              onClick={() => setDialogOpen(false)}
            />
            <Button
              variant="destructive"
              label={t('accessKeys.delete.confirm')}
              isDisabled={!confirmed}
              isLoading={pending}
              onClick={() => void confirmDelete()}
            />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}
