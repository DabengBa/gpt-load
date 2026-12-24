import {
  Banner,
  Button,
  Card,
  CheckboxInput,
  Divider,
  Icon,
  ScrollableArea,
  SegmentedControl,
  SegmentedControlItem,
  Stack,
  StackItem,
  Text,
  TextInput,
  Toolbar,
  VisuallyHidden,
} from '@astryxdesign/core'
import { Plus, Search, X } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'

import type { AccessKeyFiltersDto, AccessProtocol } from '@shared/control/types'
import type {
  AccessKeyScopeDimension,
  AccessKeyScopeMode,
  AccessKeyScopeModes,
  GroupCatalogState,
} from '@shared/domain/access-keys/access-key-scope'

import { useT } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'

export type AccessKeyScopeValue = string | number

export interface AccessKeyScopeOption {
  value: AccessKeyScopeValue
  label: string
  description?: string
  disabled?: boolean
}

function ScopeMultiSelect({
  id,
  label,
  options,
  value,
  onChange,
  disabled = false,
  loading = false,
  searchable = true,
  autoFocusSearch = false,
  searchLabel,
  searchPlaceholder = '',
  emptyLabel,
  loadingLabel,
}: {
  id: string
  label: string
  options: AccessKeyScopeOption[]
  value: AccessKeyScopeValue[]
  onChange: (value: AccessKeyScopeValue[]) => void
  disabled?: boolean
  loading?: boolean
  searchable?: boolean
  autoFocusSearch?: boolean
  searchLabel: string
  searchPlaceholder?: string
  emptyLabel: string
  loadingLabel: string
}) {
  const t = useT()
  const searchRef = useRef<HTMLInputElement>(null)
  const autofocusedRef = useRef(false)
  const [query, setQuery] = useState('')

  const selected = new Set(value)
  const normalizedQuery = query.trim().toLocaleLowerCase()
  const filteredOptions =
    !searchable || normalizedQuery === ''
      ? options
      : options.filter((option) =>
          `${option.label} ${option.description ?? ''}`
            .toLocaleLowerCase()
            .includes(normalizedQuery),
        )
  const selectedOptions = value.map((entry) => {
    const option = options.find((candidate) => candidate.value === entry)
    return {
      value: entry,
      label: option?.label ?? String(entry),
      description: option?.description,
    }
  })
  const selectedCountText = t('accessKeys.drawer.selectedCount', { count: value.length })
  const inert = disabled || loading
  const unavailableMessage = t('accessKeys.drawer.staleGroupScopeInvalid')

  useEffect(() => {
    if (autofocusedRef.current) return
    if (!autoFocusSearch || !searchable || inert) return
    autofocusedRef.current = true
    searchRef.current?.focus()
  }, [autoFocusSearch, searchable, inert])

  function toggle(entry: AccessKeyScopeValue, checked: boolean): void {
    if (inert) return
    onChange(
      checked ? [...new Set([...value, entry])] : value.filter((current) => current !== entry),
    )
  }

  function remove(entry: AccessKeyScopeValue): void {
    if (inert) return
    onChange(value.filter((current) => current !== entry))
  }

  function clear(): void {
    if (inert) return
    onChange([])
  }

  return (
    <Stack as="section" gap={2} aria-labelledby={`${id}-label`}>
      <VisuallyHidden id={`${id}-label`}>{label}</VisuallyHidden>
      {selectedOptions.length > 0 && (
        <Stack direction="horizontal" align="center" wrap="wrap" gap={1.5} aria-label={selectedCountText}>
          {selectedOptions.map((option) => (
            <Button
              key={String(option.value)}
              type="button"
              variant="secondary"
              size="sm"
              label={option.description ? `${option.label} · ${option.description}` : option.label}
              aria-label={t('accessKeys.drawer.removeSelection', { label: option.label })}
              endContent={<Icon icon={X} size="xsm" />}
              isDisabled={inert}
              onClick={() => remove(option.value)}
            />
          ))}
        </Stack>
      )}

      <Divider />

      <Stack id={`${id}-picker`} gap={2}>
        <Toolbar
          label={label}
          startContent={
            <Text as="span" type="supporting" color="secondary" aria-live="polite">
              {selectedCountText}
            </Text>
          }
          endContent={
            value.length > 0 ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                label={t('accessKeys.drawer.clearSelected')}
                isDisabled={inert}
                onClick={clear}
              />
            ) : undefined
          }
        />

        {searchable && (
          <TextInput
            id={`${id}-search`}
            ref={searchRef}
            label={searchLabel}
            isLabelHidden
            placeholder={searchPlaceholder}
            value={query}
            isDisabled={inert}
            hasClear
            size="sm"
            startIcon={<Icon icon={Search} size="sm" />}
            onChange={setQuery}
            hasAutoCorrect={false}
            hasSpellCheck={false}
          />
        )}

        {loading ? (
          <Text as="p" type="supporting" color="secondary" role="status">
            {loadingLabel}
          </Text>
        ) : filteredOptions.length === 0 ? (
          <Text as="p" type="supporting" color="secondary">
            {emptyLabel}
          </Text>
        ) : (
          <Card padding={0}>
            <ScrollableArea label={label} height={252}>
              <Stack gap={0} role="group" aria-label={label}>
                {filteredOptions.map((option, index) => {
                  const optionDisabled = inert || Boolean(option.disabled)
                  return (
                    <Stack key={String(option.value)} gap={0}>
                      {index > 0 && <Divider />}
                      <Stack
                        padding={2}
                        role="presentation"
                        onClick={(event) => {
                          if (optionDisabled || (event.target as HTMLElement).closest('input, label'))
                            return
                          toggle(option.value, !selected.has(option.value))
                        }}
                      >
                        <CheckboxInput
                          id={`${id}-option-${String(option.value)}`}
                          label={option.label}
                          value={selected.has(option.value)}
                          description={option.description}
                          isDisabled={optionDisabled}
                          disabledMessage={option.disabled ? unavailableMessage : undefined}
                          size="sm"
                          onChange={(checked) => toggle(option.value, checked)}
                        />
                      </Stack>
                    </Stack>
                  )
                })}
              </Stack>
            </ScrollableArea>
          </Card>
        )}
      </Stack>
    </Stack>
  )
}

function PermissionNote({ label }: { label: string }) {
  return (
    <InlineNotice tone="info" appearance="hint">
      {label}
    </InlineNotice>
  )
}

function ScopeFieldset({
  title,
  description,
  modeControl,
  children,
}: {
  title: string
  description: string
  modeControl: ReactNode
  children: ReactNode
}) {
  return (
    <Card padding={0}>
      <Stack as="section" gap={0} aria-label={title}>
        <Stack padding={3}>
          <Toolbar
            label={title}
            startContent={
              <Stack gap={0.5}>
                <Text as="span" type="body" weight="semibold">
                  {title}
                </Text>
                <Text as="span" type="supporting" color="secondary">
                  {description}
                </Text>
              </Stack>
            }
            endContent={modeControl}
          />
        </Stack>
        <Divider />
        <Stack padding={3} gap={2}>
          {children}
        </Stack>
      </Stack>
    </Card>
  )
}

export function AccessKeyScopeEditor({
  modes,
  filters,
  groupOptions,
  groupCatalogState,
  protocolOptions,
  modelOptions,
  modelInput,
  disabled,
  modelMismatch,
  onSetScopeMode,
  onGroupsChange,
  onProtocolsChange,
  onModelsChange,
  onModelInputChange,
  onAddModel,
}: {
  modes: AccessKeyScopeModes
  filters: AccessKeyFiltersDto
  groupOptions: AccessKeyScopeOption[]
  groupCatalogState: GroupCatalogState
  protocolOptions: readonly AccessProtocol[]
  modelOptions: AccessKeyScopeOption[]
  modelInput: string
  disabled: boolean
  modelMismatch: boolean
  onSetScopeMode: (dimension: AccessKeyScopeDimension, mode: AccessKeyScopeMode) => void
  onGroupsChange: (groupIDs: number[]) => void
  onProtocolsChange: (protocols: AccessProtocol[]) => void
  onModelsChange: (models: string[]) => void
  onModelInputChange: (value: string) => void
  onAddModel: () => void
}) {
  const t = useT()
  const protocolMultiSelectOptions: AccessKeyScopeOption[] = protocolOptions.map((protocol) => ({
    value: protocol,
    label: protocol,
  }))

  const catalogUnavailable = (): boolean =>
    groupCatalogState === 'loading' || groupCatalogState === 'error'

  const optionDisabled = (dimension: 'protocols' | 'models'): boolean =>
    disabled || modes[dimension] !== 'restricted' || catalogUnavailable()

  const modeDisabled = (dimension: AccessKeyScopeDimension): boolean => {
    if (disabled) return true
    return dimension === 'groups' ? groupCatalogState !== 'ready' : catalogUnavailable()
  }

  const scopeModeControl = (dimension: AccessKeyScopeDimension, label: string) => (
    <SegmentedControl
      value={modes[dimension]}
      label={label}
      size="sm"
      isDisabled={modeDisabled(dimension)}
      onChange={(value) => {
        if (value === 'all' || value === 'restricted') onSetScopeMode(dimension, value)
      }}
    >
      <SegmentedControlItem value="all" label={t('accessKeys.drawer.scopeAll')} />
      <SegmentedControlItem value="restricted" label={t('accessKeys.drawer.scopeRestricted')} />
    </SegmentedControl>
  )

  const updateGroups = (values: AccessKeyScopeValue[]): void => {
    onGroupsChange(values.filter((entry): entry is number => typeof entry === 'number'))
  }

  const updateModels = (values: AccessKeyScopeValue[]): void => {
    onModelsChange(values.filter((entry): entry is string => typeof entry === 'string'))
  }

  const updateProtocols = (values: AccessKeyScopeValue[]): void => {
    const allowed = new Set<AccessProtocol>(protocolOptions)
    onProtocolsChange(
      values.filter(
        (entry): entry is AccessProtocol =>
          typeof entry === 'string' && allowed.has(entry as AccessProtocol),
      ),
    )
  }

  return (
    <Stack gap={3}>
      <ScopeFieldset
        title={t('accessKeys.drawer.groups')}
        description={t('accessKeys.drawer.groupsDescription')}
        modeControl={scopeModeControl('groups', t('accessKeys.drawer.groups'))}
      >
        {modes.groups === 'all' ? (
          <PermissionNote label={t('accessKeys.drawer.allGroupsAllowed')} />
        ) : (
          <ScopeMultiSelect
            id="access-key-groups"
            label={t('accessKeys.drawer.groupSelectorLabel')}
            searchLabel={t('accessKeys.drawer.searchGroups')}
            searchPlaceholder={t('accessKeys.drawer.searchGroupsPlaceholder')}
            emptyLabel={t('accessKeys.drawer.noGroupOptions')}
            loadingLabel={t('accessKeys.drawer.groupOptionsLoading')}
            options={groupOptions}
            value={filters.groups}
            disabled={disabled || catalogUnavailable()}
            loading={groupCatalogState === 'loading'}
            autoFocusSearch
            onChange={updateGroups}
          />
        )}
      </ScopeFieldset>

      <ScopeFieldset
        title={t('accessKeys.drawer.protocols')}
        description={t('accessKeys.drawer.protocolsDescription')}
        modeControl={scopeModeControl('protocols', t('accessKeys.drawer.protocols'))}
      >
        {modes.protocols === 'all' ? (
          <PermissionNote label={t('accessKeys.drawer.allProtocolsAllowed')} />
        ) : (
          <ScopeMultiSelect
            id="access-key-protocols"
            label={t('accessKeys.drawer.protocolSelectorLabel')}
            searchLabel={t('accessKeys.drawer.protocols')}
            emptyLabel={t('accessKeys.drawer.noProtocolOptions')}
            loadingLabel={t('accessKeys.drawer.groupOptionsLoading')}
            options={protocolMultiSelectOptions}
            value={filters.protocols}
            disabled={optionDisabled('protocols')}
            searchable={false}
            onChange={updateProtocols}
          />
        )}
      </ScopeFieldset>

      <ScopeFieldset
        title={t('accessKeys.drawer.models')}
        description={t('accessKeys.drawer.modelsScopeDescription')}
        modeControl={scopeModeControl('models', t('accessKeys.drawer.models'))}
      >
        {modes.models === 'all' ? (
          <PermissionNote label={t('accessKeys.drawer.allModelsAllowed')} />
        ) : (
          <Stack gap={2}>
            <ScopeMultiSelect
              id="access-key-models"
              label={t('accessKeys.drawer.modelSelectorLabel')}
              searchLabel={t('accessKeys.drawer.searchModels')}
              searchPlaceholder={t('accessKeys.drawer.searchModelsPlaceholder')}
              emptyLabel={t('accessKeys.drawer.noModelOptions')}
              loadingLabel={t('accessKeys.drawer.groupOptionsLoading')}
              options={modelOptions}
              value={filters.models}
              disabled={optionDisabled('models')}
              loading={groupCatalogState === 'loading'}
              autoFocusSearch
              onChange={updateModels}
            />
            <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
              <StackItem size="fill">
                <TextInput
                  label={t('accessKeys.drawer.modelInputLabel')}
                  isLabelHidden
                  size="sm"
                  width="100%"
                  value={modelInput}
                  type="text"
                  autoComplete="off"
                  placeholder={t('accessKeys.drawer.modelPlaceholder')}
                  isDisabled={optionDisabled('models')}
                  onChange={onModelInputChange}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      event.preventDefault()
                      onAddModel()
                    }
                  }}
                />
              </StackItem>
              <Button
                variant="secondary"
                size="sm"
                isDisabled={optionDisabled('models') || modelInput.trim() === ''}
                icon={<Icon icon={Plus} size="sm" />}
                label={t('accessKeys.drawer.addModel')}
                onClick={onAddModel}
              />
            </Stack>
            {modelMismatch && (
              <Banner status="warning" role="status" title={t('accessKeys.drawer.modelRouteRisk')} />
            )}
          </Stack>
        )}
      </ScopeFieldset>
    </Stack>
  )
}
