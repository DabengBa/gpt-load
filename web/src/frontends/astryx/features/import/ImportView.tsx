import * as stylex from '@stylexjs/stylex'
import { SegmentedControl, SegmentedControlItem, Heading, Text } from '@astryxdesign/core'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { useEffect, useRef, useState } from 'react'

import { pagePath } from '@shared/routing/page-routes'
import {
  isCanonicalImportRouteQuery,
  parseImportRouteQuery,
  serializeImportRouteQuery,
} from '@shared/routing/import-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import type { ExistingGroupImportDraft, ImportDraft } from '@shared/domain/import/model-draft'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { ExistingGroupImport } from './ExistingGroupImport'
import { useImportOperationMode, type ImportOperationMode } from './import-operation'
import { NewGroupImport } from './NewGroupImport'
import { useScriptcatPayload } from './use-scriptcat-payload'

/**
 * Classic features/import/ImportView.vue — mode switcher + recovery draft
 * hand-off. The shared codec canonicalizes the URL via validateSearch; the
 * recovery-mode redirect below mirrors the classic setup-time replace for the
 * cases validateSearch cannot invent (a recovered draft carrying group_id).
 */
function recoveredNewImportDraft(
  effectiveRecovered: ReturnType<ReturnType<typeof useAppServices>['importRecovery']['consume']>,
  recoveredDraft: ReturnType<ReturnType<typeof useAppServices>['importRecovery']['consume']>,
  clearedRecoveryOnSwitch: boolean,
  scriptcatPayload: ReturnType<typeof useScriptcatPayload>,
  activeMode: ImportOperationMode,
): ImportDraft | null {
  return effectiveRecovered?.mode === 'new'
    ? effectiveRecovered
    : recoveredDraft === null &&
        !clearedRecoveryOnSwitch &&
        scriptcatPayload &&
        activeMode === 'new'
      ? {
          mode: 'new',
          channel_id: '',
          params: { base_url: scriptcatPayload.baseURL },
          proxy: { mode: 'inherit', url: '' },
          name: scriptcatPayload.groupName,
          provider_url: scriptcatPayload.providerUrl,
          site_user_id: '',
          credentials: scriptcatPayload.apiKey,
          models: [],
        }
      : null
}

export function ImportView() {
  const t = useT()
  const services = useAppServices()
  const navigate = useNavigate()
  const { rawSearch, searchStr, pathname } = useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
  const importRoutePath = pagePath('import')
  const routeState = parseImportRouteQuery(rawSearch)
  const hasGroupContext = Object.prototype.hasOwnProperty.call(rawSearch, 'group_id')
  const operationMode = useImportOperationMode()

  // Classic `recoveredDraft = ref(recovery.consume())` — consumed exactly once
  // per page mount (initialDraft prop, not a reactive source afterwards).
  const [recoveredDraft] = useState(() => services.importRecovery.consume())
  const scriptcatPayload = useScriptcatPayload()

  const activeMode: ImportOperationMode =
    operationMode ??
    (hasGroupContext
      ? 'existing'
      : (recoveredDraft?.mode ?? (routeState.mode === 'existing' ? 'existing' : 'new')))

  // Classic setup-time + watch(operationMode, immediate) canonicalization that
  // validateSearch cannot cover: a recovered draft overrides the URL mode.
  const canonicalizedRef = useRef(false)
  useEffect(() => {
    if (pathname !== importRoutePath) return
    if (canonicalizedRef.current) return
    canonicalizedRef.current = true
    if (operationMode) return
    if (hasGroupContext) {
      if (routeState.mode !== 'existing') {
        void navigate({
          to: pagePath('import'),
          search: serializeImportRouteQuery({
            mode: 'existing',
            groupID: routeState.groupID,
            discoveryFilter: 'unadded',
          }),
          replace: true,
        })
      }
      return
    }
    if (recoveredDraft?.mode === 'existing') {
      void navigate({
        to: pagePath('import'),
        search: serializeImportRouteQuery({
          mode: 'existing',
          groupID: recoveredDraft.group_id ?? undefined,
          discoveryFilter: 'unadded',
        }),
        replace: true,
      })
      return
    }
    if (recoveredDraft?.mode === 'new' && routeState.mode !== 'new') {
      void navigate({
        to: pagePath('import'),
        search: serializeImportRouteQuery({
          mode: 'new',
          discoveryFilter: 'unadded',
        }),
        replace: true,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one-shot on mount
  }, [])

  // Classic watch(operationMode, immediate): a live operation pins the URL
  // mode (existing keeps its group_id context).
  useEffect(() => {
    // Guard: this effect can flush during the commit that unmounts ImportView
    // (e.g. a success navigation); a late pin must never pull the user back.
    if (pathname !== importRoutePath) return
    if (!operationMode || routeState.mode === operationMode) return
    void navigate({
      to: pagePath('import'),
      search: serializeImportRouteQuery(
        operationMode === 'existing' && hasGroupContext
          ? {
              mode: 'existing',
              groupID: routeState.groupID,
              discoveryFilter: 'unadded',
            }
          : { mode: operationMode, discoveryFilter: 'unadded' },
      ),
      replace: true,
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mirrors the mode watch
  }, [operationMode])

  // Classic watch(route.query, deep, immediate): belt-and-braces replace for
  // anything validateSearch let through (defense in depth, no-op normally).
  useEffect(() => {
    if (pathname !== importRoutePath) return
    const next = parseImportRouteQuery(rawSearch)
    if (!isCanonicalImportRouteQuery(rawSearch, next)) {
      void navigate({
        to: pagePath('import'),
        search: serializeImportRouteQuery(next),
        replace: true,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the URL string
  }, [searchStr])

  const [clearedRecoveryOnSwitch, setClearedRecoveryOnSwitch] = useState(false)

  function selectMode(mode: string): void {
    if (mode !== 'new' && mode !== 'existing') return
    if (operationMode || activeMode === mode) return
    // Classic `recoveredDraft.value = null` on manual switch.
    if (!clearedRecoveryOnSwitch) setClearedRecoveryOnSwitch(true)
    void navigate({
      to: pagePath('import'),
      search: serializeImportRouteQuery({ mode, discoveryFilter: 'unadded' }),
    })
  }

  const effectiveRecovered = clearedRecoveryOnSwitch ? null : recoveredDraft
  const recoveredNewDraft = recoveredNewImportDraft(
    effectiveRecovered,
    recoveredDraft,
    clearedRecoveryOnSwitch,
    scriptcatPayload,
    activeMode,
  )
  const recoveredExistingDraft: ExistingGroupImportDraft | null =
    effectiveRecovered?.mode === 'existing' ? effectiveRecovered : null

  return (
    <section {...stylex.props(styles.page)} aria-labelledby="import-page-title">
      <Text as="div" type="inherit" display="block" xstyle={styles.header}>
        <Heading level={1} id="import-page-title" xstyle={styles.title}>
          {t('import.title')}
        </Heading>
        <Text as="div" type="inherit" display="block" xstyle={styles.modeControl}>
          <SegmentedControl
            value={activeMode}
            label={t('import.mode.label')}
            size="sm"
            onChange={selectMode}
          >
            <SegmentedControlItem
              xstyle={styles.mobileSegment}
              value="new"
              label={t('import.mode.new')}
              isDisabled={operationMode !== null && operationMode !== 'new'}
            />
            <SegmentedControlItem
              xstyle={styles.mobileSegment}
              value="existing"
              label={t('import.mode.existing')}
              isDisabled={operationMode !== null && operationMode !== 'existing'}
            />
          </SegmentedControl>
        </Text>
      </Text>
      {activeMode === 'new' ? (
        <NewGroupImport initialDraft={recoveredNewDraft} />
      ) : (
        <ContentPanel>
          <ExistingGroupImport initialDraft={recoveredExistingDraft} />
        </ContentPanel>
      )}
    </section>
  )
}

const narrow = '@media (max-width: 680px)'

const styles = stylex.create({
  page: {
    width: '100%',
    minWidth: 0,
    paddingTop: 'var(--space-3)',
    paddingBottom: 'var(--space-4)',
    paddingInline: {
      default: 'var(--stage-padding-inline)',
      [narrow]: 'var(--stage-padding-inline-compact)',
    },
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    paddingBottom: 'var(--space-2)',
  },
  title: {
    margin: 0,
    fontSize: 'var(--text-heading-2-size, 20px)',
    fontWeight: 650,
    lineHeight: 1.4,
  },
  modeControl: {
    minWidth: 0,
  },
  mobileSegment: {
    minHeight: { default: null, [narrow]: 'var(--touch-target)' },
  },
})
