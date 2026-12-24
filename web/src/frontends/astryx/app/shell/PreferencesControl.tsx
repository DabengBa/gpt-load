import { Button, IconButton, Icon, Stack, Text } from '@astryxdesign/core'
import { Popover } from '@astryxdesign/core/Popover'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'
import * as stylex from '@stylexjs/stylex'
import { useRouter } from '@tanstack/react-router'
import { LogOut, Menu, Monitor, Moon, Sun } from 'lucide-react'
import { useEffect, useState, useSyncExternalStore, type ReactNode } from 'react'

import { supportedLocales, type AppLocale } from '@shared/preferences/locale'
import type { AppTheme } from '@shared/controllers/theme'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../i18n'
import { useAppServices } from '../services'
import { useThemePreference } from '../../theme/theme-preference'

const styles = stylex.create({
  panel: {
    display: 'grid',
    width: '100%',
    gap: '10px',
    minWidth: '216px',
  },
  group: {
    display: 'grid',
    gap: '6px',
    minWidth: 0,
  },
  label: {
    color: 'var(--color-text-secondary)',
    fontSize: 'var(--text-supporting-size)',
    fontWeight: 400,
    letterSpacing: '0.06em',
    textTransform: 'uppercase',
  },
  segments: {
    alignSelf: 'stretch',
    width: '100%',
  },
  divider: {
    height: '1px',
    margin: '0 -10px',
    backgroundColor: 'var(--color-border-subtle)',
  },
  action: {
    justifyContent: 'flex-start',
    width: '100%',
    minHeight: 'var(--control-md)',
    paddingInline: 'var(--space-3)',
  },
  mobileNav: {
    display: { default: 'none', '@media (max-width: 860px)': 'block' },
  },
})

interface SegmentOption<T extends string> {
  value: T
  labelKey: MessageId
  icon?: ReactNode
}

function Segments<T extends string>({
  name,
  label,
  options,
  value,
  onChange,
}: {
  name: string
  label: string
  options: readonly SegmentOption<T>[]
  value: T
  onChange: (value: T) => void
}) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.group}>
      <Text as="span" type="inherit" xstyle={styles.label}>{label}</Text>
      <SegmentedControl
        data-name={name}
        xstyle={styles.segments}
        label={label}
        value={value}
        size="sm"
        layout="fill"
        onChange={(next) => {
          if (options.some((option) => option.value === next)) onChange(next as T)
        }}
      >
        {options.map((option) => (
          <SegmentedControlItem
            key={option.value}
            value={option.value}
            label={t(option.labelKey)}
            icon={option.icon}
          />
        ))}
      </SegmentedControl>
    </Text>
  )
}

const themeOptions: readonly SegmentOption<AppTheme>[] = [
  { value: 'system', labelKey: 'shell.themeSystem', icon: <Icon icon={Monitor} size="sm" /> },
  { value: 'light', labelKey: 'shell.themeLight', icon: <Icon icon={Sun} size="sm" /> },
  { value: 'dark', labelKey: 'shell.themeDark', icon: <Icon icon={Moon} size="sm" /> },
]

const localeOptions: readonly SegmentOption<AppLocale>[] = [
  { value: 'zh-CN', labelKey: 'shell.localeZhShort' },
  { value: 'en-US', labelKey: 'shell.localeEnShort' },
]

function PreferencesPanel({
  showSignOut = false,
  mobileNav,
  onSignOut,
}: {
  showSignOut?: boolean
  mobileNav?: ReactNode
  onSignOut?: () => void
}) {
  const t = useT()
  const services = useAppServices()
  const [theme, setTheme] = useThemePreference()
  const locale = useSyncExternalStore(services.i18n.subscribe, services.i18n.getSnapshot).locale

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.panel}>
      {mobileNav !== undefined && (
        <>
          <Text as="div" type="inherit" display="block" xstyle={styles.mobileNav}>{mobileNav}</Text>
          <Text as="div" type="inherit" display="block" xstyle={styles.mobileNav} role="separator">
            <Stack xstyle={styles.divider} />
          </Text>
        </>
      )}
      <Segments
        name="theme"
        label={t('shell.theme')}
        options={themeOptions}
        value={theme}
        onChange={setTheme}
      />
      <Segments
        name="locale"
        label={t('shell.language')}
        options={localeOptions}
        value={locale}
        onChange={(next) => {
          if (supportedLocales.includes(next)) void services.i18n.setLocale(next)
        }}
      />
      {showSignOut && <Stack xstyle={styles.divider} />}
      {showSignOut && (
        <Button
          {...stylex.props(styles.action)}
          type="button"
          variant="ghost"
          size="sm"
          label={t('shell.signOut')}
          icon={<Icon icon={LogOut} size="sm" />}
          onClick={onSignOut}
        />
      )}
    </Text>
  )
}

export function PreferencesControl({
  triggerLabel,
  showSignOut = false,
  mobileNav,
  onSignOut,
}: {
  triggerLabel?: string
  showSignOut?: boolean
  mobileNav?: ReactNode
  onSignOut?: () => void
}) {
  const t = useT()
  const [open, setOpen] = useState(false)
  const router = useRouter()
  useEffect(() => {
    if (!open || mobileNav === undefined) return
    return router.subscribe('onResolved', () => setOpen(false))
  }, [open, mobileNav, router])
  return (
    <Popover
      isOpen={open}
      onOpenChange={setOpen}
      placement="below"
      alignment="end"
      label={triggerLabel || t('shell.preferences')}
      content={
        <PreferencesPanel
          showSignOut={showSignOut}
          mobileNav={mobileNav}
          onSignOut={() => {
            setOpen(false)
            onSignOut?.()
          }}
        />
      }
    >
      <IconButton
        label={triggerLabel || t('shell.preferences')}
        icon={<Icon icon={Menu} size="sm" />}
        variant="secondary"
        data-testid="preferences-trigger"
      />
    </Popover>
  )
}
