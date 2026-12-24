import { useEffect, useMemo, useRef, useState } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  AccessKeyDto,
  AccessKeyFiltersDto,
  AccessProtocol,
  GroupOptionDto,
} from '@shared/control/types'
import { isAccessKeyDraftValid } from '@shared/domain/access-keys/access-key-patch'
import { accessKeyProtocolOptions } from '@shared/domain/access-keys/access-key-options'
import type {
  AccessKeyScopeDimension,
  AccessKeyScopeMode,
  GroupCatalogState,
} from '@shared/domain/access-keys/access-key-scope'
import type { PendingAccessKeyCreateOperation } from '@shared/domain/access-keys/access-key-create-operation'
import type { PendingAccessKeyEditOperation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'

import type { AccessKeyFormFieldsHandle } from './AccessKeyFormFields'
import { useT } from '../../app/i18n'
import { useAccessKeyDrawerController } from './use-access-key-drawer'
import { useUnsavedChanges } from '../../app/use-unsaved-changes'

import { AccessKeyDrawerRoot } from './parts/drawerRoot'
import { blockerAnchorFor, mutationFeedbackKeyFor, saveBlockerKeyFor } from './parts/drawerState'
import {
  canChangeScopeValue as canChangeScopeValueFor,
  changedValues,
  withNormalizedModels,
} from './parts/drawerScopeChanges'
import { drawerDerived } from './parts/drawerDerived'
import { deriveDrawerScope } from './parts/drawerScope'

export function AccessKeyDrawer({
  open,
  record: accessKey,
  groups,
  channels,
  total,
  groupCatalogState,
  createOperation,
  editOperation,
  rotateOperation,
  onCreateOperation,
  onEditOperation,
  onRotateOperation,
  onOpenChange,
  onSaved,
  onRotated,
  onDeleted,
  renderUnsavedDialog,
}: {
  open: boolean
  record: AccessKeyDto | null
  groups: readonly GroupOptionDto[]
  channels: readonly ChannelDto[]
  total: number
  groupCatalogState: GroupCatalogState
  createOperation: PendingAccessKeyCreateOperation | null
  editOperation: PendingAccessKeyEditOperation | null
  rotateOperation: PendingAccessKeyRotateOperation | null
  onCreateOperation: (operation: PendingAccessKeyCreateOperation | null) => void
  onEditOperation: (operation: PendingAccessKeyEditOperation | null) => void
  onRotateOperation: (operation: PendingAccessKeyRotateOperation | null) => void
  onOpenChange: (open: boolean) => Promise<void>
  onSaved: (kind: 'created' | 'updated', name: string) => void
  onRotated: (name: string) => void
  onDeleted: (name: string) => void
  // The unsaved-changes dialog reads a shared controller store; hosts that
  // already mount a useUnsavedChanges dialog (e.g. SettingsView) set this to
  // false so only one AlertDialog instance renders.
  renderUnsavedDialog?: boolean
}) {
  const t = useT()
  const formFieldsRef = useRef<AccessKeyFormFieldsHandle | null>(null)
  const openRef = useRef(open)
  // Synced in an effect (refs must not be written during render). Declared
  // before the open/close effect below so it always runs first in the commit
  // where `open` flips — the controller's isOpen() getter is only read from
  // async callbacks, never during render.
  useEffect(() => {
    openRef.current = open
  }, [open])

  const groupCatalog = useMemo(
    () => ({ state: groupCatalogState, ids: groups.map(({ id }) => id) }),
    [groupCatalogState, groups],
  )

  const { controller, snapshot } = useAccessKeyDrawerController({
    isOpen: () => openRef.current,
    onSaved: (kind, name) => onSaved(kind, name),
    onDeleted: (name) => onDeleted(name),
    onCreateOperation,
    onEditOperation,
  })

  const [rotateOpen, setRotateOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [nameTouched, setNameTouched] = useState(false)

  const { draft, base } = snapshot
  const derived = drawerDerived(snapshot)
  const { createOperationActive, formLocked, closeBlocked, dirty } = derived

  const patchFilters = (patch: Partial<AccessKeyFiltersDto>) =>
    controller.setDraft({ ...draft, filters: { ...draft.filters, ...patch } })
  const patchScopeModes = (dimension: AccessKeyScopeDimension, mode: AccessKeyScopeMode) =>
    controller.setDraft({ ...draft, scopeModes: { ...draft.scopeModes, [dimension]: mode } })

  const protocolOptions = useMemo(() => accessKeyProtocolOptions(), [])
  const scopeState = deriveDrawerScope({
    t,
    draftFilters: draft.filters,
    draftScopeModes: draft.scopeModes,
    baseFilters: base?.filters ?? null,
    groups,
    channels,
    groupCatalogState,
  })
  const {
    groupProtocolMismatch,
    modelMismatch,
    groupOptions,
    modelOptions,
    saveBlockerKey: scopeSaveBlockerKey,
  } = scopeState
  const valid = isAccessKeyDraftValid(draft, base, groupCatalog) && !groupProtocolMismatch

  const saveBlockerKey = saveBlockerKeyFor(
    snapshot,
    derived,
    nameTouched,
    scopeSaveBlockerKey,
    valid,
  )
  const mutationFeedbackKey = mutationFeedbackKeyFor(snapshot)

  const rotateActionDisabled =
    snapshot.pending ||
    snapshot.rotationPending ||
    createOperationActive ||
    snapshot.editReconciliation !== null ||
    dirty

  // Map each save blocker to the control or section the user can act on, so
  // the footer message can navigate instead of only announcing.
  const blockerAnchor = blockerAnchorFor(saveBlockerKey)

  const focusBlocker = () => {
    if (!blockerAnchor) return
    const selector =
      blockerAnchor === 'name'
        ? 'input[name="access-key-name-input"]'
        : blockerAnchor === 'rpm'
          ? 'input[name="access-key-rpm-input"]'
          : blockerAnchor === 'costLimits'
            ? '#access-key-cost-limits'
            : '#access-key-scope'
    const target = document.querySelector<HTMLElement>(selector)
    target?.scrollIntoView({ block: 'center', behavior: 'smooth' })
    if (target instanceof HTMLElement && target.matches('input, button, [tabindex]')) {
      target.focus()
    } else {
      target?.querySelector<HTMLElement>('input, button, [tabindex]')?.focus()
    }
  }

  const unsaved = useUnsavedChanges({
    dirty: derived.unsavedDirty,
    blocked: closeBlocked,
    renderDialog: renderUnsavedDialog !== false,
  })

  // Classic watch(open/accessKey, immediate): open → resetForOpen; close →
  // clearLocalState. Runs in an effect so the controller stays consistent when
  // the view remounts the drawer (v-if gate).
  useEffect(() => {
    if (open) {
      controller.resetForOpen({ accessKey, createOperation, editOperation })
      // Two Vue nextTicks collapse into one post-commit paint — the name input
      // is present by the time effects run.
      requestAnimationFrame(() => formFieldsRef.current?.focusName())
    } else {
      controller.close()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reset keys on open+target only
  }, [open, accessKey, controller])

  const setOpen = async (value: boolean) => {
    if (!value && !(await unsaved.confirmDiscard())) return
    if (!value) controller.close()
    await onOpenChange(value)
  }

  const scopeChangeInput = {
    formLocked,
    scopeModes: draft.scopeModes,
    groupCatalogState,
    baseGroups: base?.filters.groups ?? [],
  }
  const canChangeScopeValue = (
    dimension: AccessKeyScopeDimension,
    value: number | string,
    adding: boolean,
  ) => canChangeScopeValueFor(dimension, value, adding, scopeChangeInput)

  const patchScopeSelection = (
    field: 'groups' | 'protocols' | 'models',
    values: number[] | string[],
  ) => {
    const current = draft.filters[field] as (number | string)[]
    const normalized = field === 'models' ? withNormalizedModels(values as string[]) : values
    const next = new Set<number | string>(normalized)
    for (const value of changedValues(current, next)) {
      if (!canChangeScopeValue(field, value, true)) return false
    }
    for (const value of changedValues(next, current)) {
      if (!canChangeScopeValue(field, value, false)) return false
    }
    patchFilters({ [field]: [...next] })
    return true
  }

  const setScopeMode = (dimension: AccessKeyScopeDimension, nextMode: AccessKeyScopeMode) => {
    const catalogBlocksChange =
      dimension === 'groups'
        ? groupCatalogState !== 'ready'
        : groupCatalogState === 'loading' || groupCatalogState === 'error'
    if (formLocked || catalogBlocksChange || (nextMode !== 'all' && nextMode !== 'restricted')) {
      return
    }
    patchScopeModes(dimension, nextMode)
  }

  const setGroups = (groupIDs: number[]) => void patchScopeSelection('groups', groupIDs)
  const setProtocols = (protocols: AccessProtocol[]) =>
    void patchScopeSelection('protocols', protocols)
  const setModels = (models: string[]) => void patchScopeSelection('models', models)

  const addModel = () => {
    const model = snapshot.modelInput.trim()
    if (!model || draft.filters.models.includes(model)) return
    if (!canChangeScopeValue('models', model, true)) return
    patchFilters({ models: [...draft.filters.models, model] })
    controller.setModelInput('')
  }

  const handleRotated = (next: AccessKeyDto) => {
    controller.applyRotated(next)
    onRotated(next.name)
  }

  const handleDeleted = (name: string) => {
    controller.applyDeleted(name)
  }

  const scopeCallbacks = {
    groupOptions,
    modelOptions,
    modelMismatch,
    groupCatalogState,
    modelInput: snapshot.modelInput,
    setScopeMode,
    setGroups,
    setProtocols,
    setModels,
    addModel,
    onModelInputChange: (value: string) => controller.setModelInput(value),
  }

  const saveLabel = snapshot.editReconciliation
    ? t('accessKeys.drawer.checkResult')
    : createOperationActive
      ? t('accessKeys.drawer.checkResult')
      : derived.editing
        ? t('accessKeys.drawer.saveChanges')
        : t('accessKeys.drawer.createKey')

  return (
    <AccessKeyDrawerRoot
      t={t}
      open={open}
      total={total}
      groupCatalogState={groupCatalogState}
      valid={valid}
      rotateOperation={rotateOperation}
      snapshot={snapshot}
      derived={derived}
      controller={controller}
      formFieldsRef={formFieldsRef}
      protocolOptions={protocolOptions}
      scopeState={scopeState}
      scopeCallbacks={scopeCallbacks}
      saveBlockerKey={saveBlockerKey}
      mutationFeedbackKey={mutationFeedbackKey}
      blockerAnchor={blockerAnchor}
      saveLabel={saveLabel}
      rotateActionDisabled={rotateActionDisabled}
      rotateOpen={rotateOpen}
      deleteOpen={deleteOpen}
      onRotateOpenChange={setRotateOpen}
      onDeleteOpenChange={setDeleteOpen}
      onRotateOperationChange={onRotateOperation}
      onRotated={handleRotated}
      onDeleted={handleDeleted}
      onFocusBlocker={focusBlocker}
      onSetOpen={(value) => void setOpen(value)}
      onSave={() => void controller.save(valid)}
      onNameTouched={() => setNameTouched(true)}
    />
  )
}
