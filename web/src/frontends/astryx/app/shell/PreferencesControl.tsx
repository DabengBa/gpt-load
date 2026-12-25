import {
  Button,
  Divider,
  Icon,
  IconButton,
  Popover,
  SegmentedControl,
  SegmentedControlItem,
  Stack,
  Text,
} from '@astryxdesign/core'
import { useRouter } from '@tanstack/react-router'
import { LogOut, Menu, Monitor, Moon, Sun } from 'lucide-react'
import { useEffect, useState, useSyncExternalStore, type ReactNode } from 'react'

import { supportedLocales, type AppLocale } from '@shared/preferences/locale'
import type { AppTheme } from '@shared/controllers/theme'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../i18n'
import { useAppServices } from '../services'
import { useMediaQuery } from '../use-media-query'
import { useThemePreference } from '../../theme/theme-preference'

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
    <Stack direction="vertical" gap={1}>
      <Text as="span" type="supporting" color="secondary">
        {label}
      </Text>
      <SegmentedControl
        data-name={name}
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
    </Stack>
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
  const narrow = useMediaQuery('(max-width: 860px)')

  return (
    <Stack direction="vertical" gap={3}>
      {narrow && mobileNav !== undefined && (
        <>
          {mobileNav}
          <Divider />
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
      {showSignOut && <Divider />}
      {showSignOut && (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          label={t('shell.signOut')}
          icon={<Icon icon={LogOut} size="sm" />}
          onClick={onSignOut}
        />
      )}
    </Stack>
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
