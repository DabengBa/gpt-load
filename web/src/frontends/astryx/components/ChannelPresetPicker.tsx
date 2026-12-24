import * as stylex from '@stylexjs/stylex'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import { Button, Popover, TextInput, Icon, Heading, Text, HStack, Stack } from '@astryxdesign/core'
import { ChevronDown, Search } from 'lucide-react'
import { useEffect, useId, useState, type KeyboardEvent, type ReactNode } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'

import { useT } from '@app/app/i18n'
import { ChannelIcon } from './ChannelIcon'
import { InlineNotice } from './InlineNotice'

const MAX_FEATURED_CHANNELS = 5
const FEATURED_CHANNEL_IDS = [
  'openai_compatible',
  'openai',
  'anthropic',
  'gemini',
  'multi_protocol',
]
const SPECIAL_CHANNEL_IDS = ['azure_openai', 'aws_bedrock', 'google_vertex']

interface ChannelMatch {
  channel: ChannelDto
  rank: number
  reason: string
}

const styles = stylex.create({
  root: {
    minWidth: 0,
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingTop: '22px',
    paddingBottom: 'var(--space-6)',
  },
  rootCompact: {
    borderBottomWidth: 0,
    paddingTop: 0,
    paddingBottom: 0,
  },
  header: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    marginBottom: 'var(--space-3)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
    letterSpacing: '-0.01em',
  },
  current: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  currentName: {
    color: 'var(--color-text-muted)',
    fontWeight: 560,
  },
  row: {
    position: 'relative',
  },
  selector: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  divider: {
    width: '1px',
    alignSelf: 'stretch',
    backgroundColor: 'var(--color-border-subtle)',
  },
  chips: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  chip: {
    display: 'inline-flex',
    minHeight: {
      default: 'var(--control-sm)',
      '@media (max-width: 680px)': 'var(--touch-target)',
    },
    alignItems: 'center',
    gap: 6,
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: {
      default: 'var(--color-border-control)',
      ':hover:not(:disabled)': 'var(--color-action)',
    },
    borderRadius: 'var(--radius-control)',
    backgroundColor: {
      default: 'var(--color-surface)',
      ':hover:not(:disabled)': 'var(--color-action-soft)',
    },
    color: 'var(--color-text)',
    paddingBlock: 0,
    paddingInline: '10px',
    fontSize: 'var(--text-sm)',
    cursor: { default: 'pointer', ':disabled': 'not-allowed' },
    opacity: { default: null, ':disabled': 0.5 },
  },
  chipSelected: {
    borderColor: 'var(--color-action)',
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
    fontWeight: 560,
  },
  mobileSegment: {
    minHeight: { default: null, '@media (max-width: 680px)': 'var(--touch-target)' },
  },
  caret: {
    transitionProperty: 'transform',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  caretOpen: {
    transform: 'rotate(180deg)',
  },
  panel: {
    display: 'grid',
    gap: 'var(--space-2)',
    padding: 'var(--space-2)',
    minWidth: 0,
  },
  compatibleHelp: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  options: {
    display: 'grid',
    maxHeight: '260px',
    overflowY: 'auto',
  },
  option: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    borderWidth: 0,
    borderRadius: 'var(--radius-control)',
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    paddingBlock: '6px',
    paddingInline: '8px',
    textAlign: 'start',
    cursor: 'pointer',
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
  },
  optionActive: {
    backgroundColor: 'var(--color-surface-sunken)',
  },
  optionName: {
    minWidth: 0,
    flexGrow: 1,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  optionReason: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    maxWidth: '40%',
  },
})

function highlightSegments(text: string, rawQuery: string): { text: string; matched: boolean }[] {
  const trimmed = rawQuery.trim()
  if (!trimmed) return [{ text, matched: false }]
  const at = text.toLocaleLowerCase().indexOf(trimmed.toLocaleLowerCase())
  if (at < 0) return [{ text, matched: false }]
  const segments: { text: string; matched: boolean }[] = []
  if (at > 0) segments.push({ text: text.slice(0, at), matched: false })
  segments.push({ text: text.slice(at, at + trimmed.length), matched: true })
  if (at + trimmed.length < text.length) {
    segments.push({ text: text.slice(at + trimmed.length), matched: false })
  }
  return segments
}

export interface ChannelPresetPickerProps {
  value: string | null
  channels: readonly ChannelDto[]
  selectedChannel: ChannelDto | null
  loading: boolean
  error: boolean
  disabled?: boolean
  hideHeader?: boolean
  compact?: boolean
  onSelect: (channel: ChannelDto) => void
  onRetry: () => void
}

interface ChannelPickerData {
  byID: Map<string, ChannelDto>
  featuredChannels: ChannelDto[]
  otherChannels: ChannelDto[]
}

/** Split channels into the featured chip row and the "more" popover list. */
function organizeChannels(channels: readonly ChannelDto[]): ChannelPickerData {
  const byID = new Map(channels.map((channel) => [channel.channel_id, channel]))
  const preferredIDs = new Set(FEATURED_CHANNEL_IDS)
  const featuredChannels = [
    ...FEATURED_CHANNEL_IDS.map((id) => byID.get(id)).filter(
      (channel): channel is ChannelDto => channel !== undefined,
    ),
    ...channels.filter((channel) => !preferredIDs.has(channel.channel_id)),
  ].slice(0, byID.has('multi_protocol') ? MAX_FEATURED_CHANNELS : MAX_FEATURED_CHANNELS - 1)

  const featuredChannelIDs = new Set(featuredChannels.map((channel) => channel.channel_id))
  const specialIDs = new Set(SPECIAL_CHANNEL_IDS)
  const otherChannels = [
    ...SPECIAL_CHANNEL_IDS.map((id) => byID.get(id)).filter(
      (channel): channel is ChannelDto =>
        channel !== undefined && !featuredChannelIDs.has(channel.channel_id),
    ),
    ...channels.filter(
      (channel) =>
        !featuredChannelIDs.has(channel.channel_id) && !specialIDs.has(channel.channel_id),
    ),
  ]
  return { byID, featuredChannels, otherChannels }
}

function matchChannel(
  channel: ChannelDto,
  normalizedQuery: string,
  channelName: (channel: ChannelDto) => string,
): ChannelMatch | null {
  const name = channelName(channel).toLocaleLowerCase()
  if (name.startsWith(normalizedQuery)) return { channel, rank: 100, reason: '' }
  if (name.includes(normalizedQuery)) return { channel, rank: 80, reason: '' }
  const originalName = channel.name.toLocaleLowerCase()
  if (originalName.startsWith(normalizedQuery)) return { channel, rank: 100, reason: channel.name }
  if (originalName.includes(normalizedQuery)) return { channel, rank: 80, reason: channel.name }
  const id = channel.channel_id
  if (id.startsWith(normalizedQuery)) return { channel, rank: 70, reason: id }
  if (id.includes(normalizedQuery)) return { channel, rank: 60, reason: id }
  for (const term of channel.search_terms) {
    const lower = term.toLocaleLowerCase()
    if (lower.startsWith(normalizedQuery)) return { channel, rank: 50, reason: term }
    if (lower.includes(normalizedQuery)) return { channel, rank: 30, reason: term }
  }
  // The server-side search this replaced also matched descriptions, which is
  // the only way "microsoft" reaches Azure OpenAI. Rank it last so it never
  // outranks a name or alias hit.
  if (channel.description.toLocaleLowerCase().includes(normalizedQuery)) {
    return { channel, rank: 10, reason: channel.description }
  }
  return null
}

function computeRanks(
  channels: readonly ChannelDto[],
  otherChannels: readonly ChannelDto[],
  normalizedQuery: string,
  channelName: (channel: ChannelDto) => string,
): ChannelMatch[] {
  if (!normalizedQuery) {
    return otherChannels.map((channel) => ({ channel, rank: 0, reason: '' }))
  }
  return channels
    .map((channel, index) => ({
      index,
      match: matchChannel(channel, normalizedQuery, channelName),
    }))
    .filter((row): row is { index: number; match: ChannelMatch } => row.match !== null)
    .sort((a, b) => b.match.rank - a.match.rank || a.index - b.index)
    .map((row) => row.match)
}

function HighlightedText({ text, query }: { text: string; query: string }) {
  return (
    <>
      {highlightSegments(text, query).map((segment, segIndex) =>
        segment.matched ? <mark key={segIndex}>{segment.text}</mark> : segment.text,
      )}
    </>
  )
}

interface PickerModel {
  featuredChannels: ChannelDto[]
  extraChannel: ChannelDto | null
  rankedMatches: ChannelMatch[]
  activeOptionId: string | undefined
  matchFingerprint: string
  channelListId: string
  compatibleHelpId: string
}

/** All derived picker state (channel split + search ranking + a11y ids). */
function usePickerModel({
  channels,
  selectedChannel,
  query,
  activeIndex,
  channelName,
  identity,
}: {
  channels: readonly ChannelDto[]
  selectedChannel: ChannelDto | null
  query: string
  activeIndex: number
  channelName: (channel: ChannelDto) => string
  identity: string
}): PickerModel {
  const { featuredChannels, otherChannels } = organizeChannels(channels)
  const featuredChannelIDs = new Set(featuredChannels.map((channel) => channel.channel_id))
  const extraChannel =
    selectedChannel && !featuredChannelIDs.has(selectedChannel.channel_id) ? selectedChannel : null

  const normalizedQuery = query.trim().toLocaleLowerCase()
  const searchMatches = computeRanks(channels, otherChannels, normalizedQuery, channelName)
  const compatibleAlternative =
    normalizedQuery && searchMatches.length === 0
      ? channels.find((channel) => channel.channel_id === 'openai_compatible')
      : undefined
  const rankedMatches: ChannelMatch[] = compatibleAlternative
    ? [{ channel: compatibleAlternative, rank: 0, reason: '' }]
    : searchMatches

  const channelListId = `${identity}-channel-list`
  const matchFingerprint = rankedMatches.map((match) => match.channel.channel_id).join(',')
  const activeOptionId = rankedMatches[activeIndex]
    ? `${identity}-channel-${rankedMatches[activeIndex].channel.channel_id}`
    : undefined
  return {
    featuredChannels,
    extraChannel,
    rankedMatches,
    activeOptionId,
    matchFingerprint,
    channelListId,
    compatibleHelpId: `${channelListId}-compatible-help`,
  }
}

interface PickerSearchProps {
  matches: readonly ChannelMatch[]
  extraChannel: ChannelDto | null
  query: string
  open: boolean
  disabled: boolean
  value: string | null
  activeIndex: number
  activeOptionId: string | undefined
  listId: string
  compatibleHelpId: string
  optionId: (id: string) => string
  channelName: (channel: ChannelDto) => string
  onQueryChange: (query: string) => void
  onOpenChange: (open: boolean) => void
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void
  onChoose: (channel: ChannelDto) => void
  onActiveIndexChange: (index: number) => void
  searchLabel: string
  moreLabel: string
  noMatchesLabel: string
  compatibleHelpLabel: string
  useCompatibleLabel: string
}

/** Header + status region; the main picker's only always-visible chrome. */
function PickerStatus({
  hideHeader,
  selectedChannel,
  channelName,
  titleLabel,
  currentLabel,
  loadingLabel,
  loadFailedLabel,
  retryLabel,
  initialLoading,
  loadFailed,
  refreshing,
  onRetry,
}: {
  hideHeader: boolean
  selectedChannel: ChannelDto | null
  channelName: (channel: ChannelDto) => string
  titleLabel: string
  currentLabel: string
  loadingLabel: string
  loadFailedLabel: string
  retryLabel: string
  initialLoading: boolean
  loadFailed: boolean
  refreshing: boolean
  onRetry: () => void
}) {
  return (
    <>
      {!hideHeader && (
        <HStack xstyle={styles.header}>
          <Heading level={2} id="channel-picker-heading" xstyle={styles.heading}>
            {titleLabel}
          </Heading>
          {selectedChannel && (
            <Text as="span" type="inherit" xstyle={styles.current}>
              <Text as="span" type="inherit">{currentLabel}</Text>
              <ChannelIcon icon={selectedChannel.icon} mark={selectedChannel.mark} />
              <Text as="span" type="inherit" xstyle={styles.currentName}>{channelName(selectedChannel)}</Text>
            </Text>
          )}
        </HStack>
      )}
      {refreshing && <Stack as="span" role="status" aria-label={loadingLabel} />}
      {initialLoading ? (
        <InlineNotice tone="neutral">{loadingLabel}</InlineNotice>
      ) : loadFailed ? (
        <InlineNotice
          tone="danger"
          action={<Button variant="ghost" size="sm" label={retryLabel} onClick={onRetry} />}
        >
          {loadFailedLabel}
        </InlineNotice>
      ) : null}
    </>
  )
}

/** Featured chips plus the "more channels" popover. */
function PickerSelector({
  featuredChannels,
  disabled,
  value,
  channelName,
  choose,
  search,
}: {
  featuredChannels: readonly ChannelDto[]
  extraChannel: ChannelDto | null
  disabled: boolean
  value: string | null
  channelName: (channel: ChannelDto) => string
  choose: (channel: ChannelDto) => void
  search: ReactNode
}) {
  const selected = (channel: ChannelDto) => value === channel.channel_id
  return (
    <HStack xstyle={styles.selector}>
      <HStack xstyle={styles.chips}>
        {featuredChannels.map((channel) => (
          <Button
            key={channel.channel_id}
            type="button"
            variant="ghost"
            label={channelName(channel)}
            xstyle={[styles.chip, selected(channel) && styles.chipSelected]}
            isDisabled={disabled}
            aria-pressed={selected(channel)}
            onClick={() => choose(channel)}
          >
            <ChannelIcon icon={channel.icon} mark={channel.mark} />
            <Text as="span" type="inherit">{channelName(channel)}</Text>
          </Button>
        ))}
        <Stack as="span" xstyle={styles.divider} aria-hidden="true" />
        {search}
      </HStack>
    </HStack>
  )
}

/** Search input + ranked option list inside the popover. */
function PickerSearch({
  matches,
  extraChannel,
  query,
  open,
  disabled,
  value,
  activeIndex,
  activeOptionId,
  listId,
  compatibleHelpId,
  optionId,
  channelName,
  onQueryChange,
  onOpenChange,
  onKeyDown,
  onChoose,
  onActiveIndexChange,
  searchLabel,
  moreLabel,
  noMatchesLabel,
  compatibleHelpLabel,
  useCompatibleLabel,
}: PickerSearchProps) {
  const compatibleAlternative =
    matches.length === 1 &&
    !matches[0].reason &&
    query.trim() !== '' &&
    matches[0].rank === 0 &&
    matches[0].channel.channel_id === 'openai_compatible'
  return (
    <Popover
      isOpen={open}
      onOpenChange={onOpenChange}
      placement="below"
      alignment="center"
      width={320}
      hasAutoFocus
      label={moreLabel}
      content={
        <Text as="div" type="inherit" display="block" xstyle={styles.panel}>
          <TextInput
            label={searchLabel}
            isLabelHidden
            placeholder={searchLabel}
            value={query}
            onChange={onQueryChange}
            onKeyDown={onKeyDown}
            hasClear
            startIcon={<Icon icon={Search} size="sm" />}
            size="sm"
            role="combobox"
            aria-autocomplete="list"
            aria-expanded={open}
            aria-controls={matches.length ? listId : undefined}
            aria-activedescendant={activeOptionId}
          />
          {(matches.length === 0 || compatibleAlternative) && (
            <InlineNotice tone="neutral" appearance="hint">
              {noMatchesLabel}
            </InlineNotice>
          )}
          {compatibleAlternative && (
            <Text as="p" display="block" id={compatibleHelpId} xstyle={styles.compatibleHelp}>
              {compatibleHelpLabel}
            </Text>
          )}
          {matches.length > 0 && (
            <Text
              as="div"
              type="inherit"
              display="block"
              id={listId}
              xstyle={styles.options}
              role="listbox"
              aria-label={moreLabel}
            >
              {matches.map((match, index) => (
                <Button
                  key={match.channel.channel_id}
                  id={optionId(match.channel.channel_id)}
                  type="button"
                  variant="ghost"
                  role="option"
                  tabIndex={-1}
                  label={compatibleAlternative ? useCompatibleLabel : channelName(match.channel)}
                  aria-selected={value === match.channel.channel_id}
                  aria-describedby={compatibleAlternative ? compatibleHelpId : undefined}
                  xstyle={[styles.option, index === activeIndex && styles.optionActive]}
                  onClick={() => onChoose(match.channel)}
                  onMouseEnter={() => onActiveIndexChange(index)}
                >
                  <ChannelIcon icon={match.channel.icon} mark={match.channel.mark} />
                  <Text as="span" type="inherit" xstyle={styles.optionName}>
                    {compatibleAlternative ? (
                      useCompatibleLabel
                    ) : (
                      <HighlightedText text={channelName(match.channel)} query={query} />
                    )}
                  </Text>
                  {match.reason && (
                    <Text as="span" type="inherit" xstyle={styles.optionReason}>
                      <HighlightedText text={match.reason} query={query} />
                    </Text>
                  )}
                </Button>
              ))}
            </Text>
          )}
        </Text>
      }
    >
      {(triggerProps) => (
        <Button
          {...triggerProps}
          type="button"
          variant="ghost"
          label={extraChannel ? channelName(extraChannel) : moreLabel}
          xstyle={[styles.chip, extraChannel !== null && styles.chipSelected]}
          isDisabled={disabled}
          aria-pressed={extraChannel !== null}
        >
          {extraChannel && <ChannelIcon icon={extraChannel.icon} mark={extraChannel.mark} />}
          <Text as="span" type="inherit">{extraChannel ? channelName(extraChannel) : moreLabel}</Text>
          <Icon icon={ChevronDown} size="xsm" xstyle={[styles.caret, open && styles.caretOpen]} />
        </Button>
      )}
    </Popover>
  )
}

export function ChannelPresetPicker({
  value,
  channels,
  selectedChannel,
  loading,
  error,
  disabled = false,
  hideHeader = false,
  compact = false,
  onSelect,
  onRetry,
}: ChannelPresetPickerProps) {
  const t = useT()
  const identity = useId()
  const initialLoading = loading && channels.length === 0
  const loadFailed = error && channels.length === 0

  function channelName(channel: ChannelDto): string {
    return channel.channel_id === 'multi_protocol'
      ? t('import.presets.followClientProtocol')
      : channel.name
  }

  const [popoverOpen, setPopoverOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [activeIndex, setActiveIndex] = useState(0)
  const {
    featuredChannels,
    extraChannel,
    rankedMatches,
    activeOptionId,
    matchFingerprint,
    channelListId,
    compatibleHelpId,
  } = usePickerModel({
    channels,
    selectedChannel,
    query,
    activeIndex,
    channelName,
    identity,
  })
  const optionId = (channelID: string) => `${identity}-channel-${channelID}`
  const [lastFingerprint, setLastFingerprint] = useState(matchFingerprint)
  if (lastFingerprint !== matchFingerprint) {
    setLastFingerprint(matchFingerprint)
    setActiveIndex(0)
  }

  // Focus stays in the search input, so the highlighted option has to be
  // scrolled into view explicitly — otherwise Enter can select a row below
  // the fold.
  useEffect(() => {
    if (!activeOptionId) return
    document.getElementById(activeOptionId)?.scrollIntoView({ block: 'nearest' })
  }, [activeOptionId])

  function onPopoverOpenChange(open: boolean): void {
    setPopoverOpen(open)
    if (open) {
      setQuery('')
      setActiveIndex(0)
    }
  }

  function choose(channel: ChannelDto): void {
    if (disabled) return
    setPopoverOpen(false)
    onSelect(channel)
  }

  function onSearchKeydown(event: KeyboardEvent<HTMLInputElement>): void {
    if (event.nativeEvent.isComposing) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActiveIndex(Math.min(activeIndex + 1, rankedMatches.length - 1))
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActiveIndex(Math.max(activeIndex - 1, 0))
    } else if (event.key === 'Enter') {
      const match = rankedMatches[activeIndex]
      if (match) {
        event.preventDefault()
        choose(match.channel)
      }
    }
  }

  return (
    <section
      {...stylex.props(styles.root, compact && styles.rootCompact)}
      aria-labelledby={hideHeader ? undefined : 'channel-picker-heading'}
      aria-label={hideHeader ? t('import.presets.title') : undefined}
    >
      <PickerStatus
        hideHeader={hideHeader}
        selectedChannel={selectedChannel}
        channelName={channelName}
        titleLabel={t('import.presets.title')}
        currentLabel={t('import.presets.current')}
        loadingLabel={t('import.presets.loading')}
        loadFailedLabel={t('import.presets.loadFailed')}
        retryLabel={t('common.retry')}
        initialLoading={initialLoading}
        loadFailed={loadFailed}
        refreshing={loading && channels.length > 0}
        onRetry={onRetry}
      />
      {!initialLoading && !loadFailed && (
        <Text as="div" type="inherit" display="block" xstyle={styles.row}>
          <PickerSelector
            featuredChannels={featuredChannels}
            extraChannel={extraChannel}
            disabled={disabled}
            value={value}
            channelName={channelName}
            choose={choose}
            search={
              <PickerSearch
                matches={rankedMatches}
                extraChannel={extraChannel}
                query={query}
                open={popoverOpen}
                disabled={disabled}
                value={value}
                activeIndex={activeIndex}
                activeOptionId={activeOptionId}
                listId={channelListId}
                compatibleHelpId={compatibleHelpId}
                optionId={optionId}
                channelName={channelName}
                onQueryChange={setQuery}
                onOpenChange={onPopoverOpenChange}
                onKeyDown={onSearchKeydown}
                onChoose={choose}
                onActiveIndexChange={setActiveIndex}
                searchLabel={t('import.presets.search')}
                moreLabel={t('import.presets.more')}
                noMatchesLabel={t('import.presets.noMatches')}
                compatibleHelpLabel={t('import.presets.compatibleHelp')}
                useCompatibleLabel={t('import.presets.useCompatible')}
              />
            }
          />
        </Text>
      )}
    </section>
  )
}
