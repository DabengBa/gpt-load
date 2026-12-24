import * as stylex from '@stylexjs/stylex'
import { Button, CheckboxInput, Icon, IconButton, SegmentedControl, SegmentedControlItem, TextInput, Text, HStack } from '@astryxdesign/core'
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

import { styles, selectStyles } from './parts/accessKeyScopeStyles'

export type AccessKeyScopeValue = string | number

/** Same shape as classic `SearchableMultiSelectOption`. */
export interface AccessKeyScopeOption {
  value: AccessKeyScopeValue
  label: string
  description?: string
  disabled?: boolean
}

/**
 * Always-open searchable checkbox list — the React port of classic
 * `SearchableMultiSelect` restricted to the `always-open` mode this editor is
 * the only consumer of. Selected values render as removable chips; the picker
 * (count, clear, optional search, option rows) stays permanently expanded.
 */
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

  // Classic `auto-focus-search`: focus the search input once the picker is
  // visible and interactive (mount for this always-open variant).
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
    <section {...stylex.props(selectStyles.root)} aria-labelledby={`${id}-label`}>
      <Text as="span" type="inherit" id={`${id}-label`} xstyle={styles.srOnly}>
        {label}
      </Text>
      <HStack xstyle={selectStyles.chips} aria-label={selectedCountText}>
        {selectedOptions.map((option) => (
          <Text as="div" type="inherit" display="block" key={String(option.value)} xstyle={selectStyles.chip}>
            <Text as="span" type="inherit" xstyle={selectStyles.chipContent}>
              <Text as="span" type="inherit">{option.label}</Text>
              {option.description ? (
                <small {...stylex.props(selectStyles.chipDescription)}>{option.description}</small>
              ) : null}
            </Text>
            <IconButton
              icon={<Icon icon={X} size="sm" />}
              size="sm"
              variant="ghost"
              xstyle={selectStyles.chipRemove}
              label={t('accessKeys.drawer.removeSelection', { label: option.label })}
              isDisabled={inert}
              onClick={() => remove(option.value)}
            />
          </Text>
        ))}
      </HStack>

      <Text as="div" type="inherit" display="block" id={`${id}-picker`} xstyle={selectStyles.picker}>
        <HStack xstyle={selectStyles.head}>
          <Text as="span" type="inherit" xstyle={selectStyles.count} aria-live="polite">
            {selectedCountText}
          </Text>
          {value.length > 0 && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              xstyle={selectStyles.clear}
              label={t('accessKeys.drawer.clearSelected')}
              isDisabled={inert}
              onClick={clear}
            />
          )}
        </HStack>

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
          <Text as="p" display="block" xstyle={selectStyles.feedback} role="status">
            {loadingLabel}
          </Text>
        ) : filteredOptions.length === 0 ? (
          <Text as="p" display="block" xstyle={selectStyles.feedback}>
            {emptyLabel}
          </Text>
        ) : (
          <Text as="div" type="inherit" display="block" xstyle={selectStyles.options} role="group" aria-label={label}>
            {filteredOptions.map((option, index) => {
              const optionDisabled = inert || Boolean(option.disabled)
              return (
                <Text
                  as="div"
                  type="inherit"
                  display="block"
                  key={String(option.value)}
                  role="presentation"
                  onClick={(event) => {
                    if (optionDisabled || (event.target as HTMLElement).closest('input, label'))
                      return
                    toggle(option.value, !selected.has(option.value))
                  }}
                  xstyle={[
                    selectStyles.option,
                    index > 0 && selectStyles.optionDivider,
                    optionDisabled && selectStyles.optionDisabled,
                  ]}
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
                </Text>
              )
            })}
          </Text>
        )}
      </Text>
    </section>
  )
}

/** "All <dimension> allowed" note that replaces the picker in `all` mode. */
function PermissionNote({ label }: { label: string }) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.permissionNote}>
      <i aria-hidden="true" {...stylex.props(styles.permissionNoteDot)} />
      {label}
    </Text>
  )
}

/**
 * One scope dimension: fieldset shell, screen-reader legend, the visible
 * title/description head, and the All/Specified `SegmentedControl`. Groups,
 * Protocols and Models differ only in copy, mode control and body, so the
 * three fieldsets share this shell instead of repeating it.
 */
function ScopeFieldset({
  title,
  description,
  sibling,
  modeControl,
  children,
}: {
  title: string
  description: string
  sibling: boolean
  modeControl: ReactNode
  children: ReactNode
}) {
  return (
    <fieldset {...stylex.props(styles.scopeEditor, sibling && styles.scopeEditorSibling)}>
      <legend {...stylex.props(styles.srOnly)}>{title}</legend>
      <Text as="div" type="inherit" display="block" xstyle={styles.scopeHead}>
        <Text as="div" type="inherit" display="block">
          <strong {...stylex.props(styles.scopeHeadTitle)}>{title}</strong>
          <small {...stylex.props(styles.scopeHeadDescription)}>{description}</small>
        </Text>
        {modeControl}
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={styles.scopeBody}>{children}</Text>
    </fieldset>
  )
}

/**
 * Port of classic `AccessKeyScopeEditor.vue` — three fieldsets (Groups,
 * Protocols, Models) each with an All/Specified `SegmentedControl`; a
 * restricted dimension expands to an always-open multi-select, and models
 * additionally allow free-form entry.
 *
 * Emit mapping: `setScopeMode` → `onSetScopeMode`, `update:groups` →
 * `onGroupsChange`, `update:protocols` → `onProtocolsChange`,
 * `update:models` → `onModelsChange`, `update:modelInput` →
 * `onModelInputChange`, `addModel` → `onAddModel`.
 */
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
    <>
      <ScopeFieldset
        title={t('accessKeys.drawer.groups')}
        description={t('accessKeys.drawer.groupsDescription')}
        sibling={false}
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
        sibling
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
        sibling
        modeControl={scopeModeControl('models', t('accessKeys.drawer.models'))}
      >
        {modes.models === 'all' ? (
          <PermissionNote label={t('accessKeys.drawer.allModelsAllowed')} />
        ) : (
          <>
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
            <Text as="div" type="inherit" display="block" xstyle={styles.modelEntry}>
              <TextInput
                containerXstyle={styles.modelEntryInput}
                label={t('accessKeys.drawer.modelInputLabel')}
                isLabelHidden
                size="sm"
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
              <Button
                variant="secondary"
                size="sm"
                isDisabled={optionDisabled('models') || modelInput.trim() === ''}
                icon={<Icon icon={Plus} size="sm" />}
                label={t('accessKeys.drawer.addModel')}
                onClick={onAddModel}
              />
            </Text>
            {modelMismatch && (
              <Text as="p" display="block" xstyle={styles.modelRisk} role="status">
                {t('accessKeys.drawer.modelRouteRisk')}
              </Text>
            )}
          </>
        )}
      </ScopeFieldset>
    </>
  )
}
