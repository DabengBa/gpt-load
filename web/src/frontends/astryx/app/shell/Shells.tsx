import {
  AppShell,
  Badge,
  HStack,
  Icon,
  Link,
  SideNav,
  Text,
  Tooltip,
  TopNav,
  VisuallyHidden,
  VStack,
} from '@astryxdesign/core'
import { navigateWithoutPrompt } from '@shared/controllers/unsaved-changes'
import { useRouter } from '@tanstack/react-router'
import {
  Activity,
  Check,
  FileText,
  Home,
  KeyRound,
  LockKeyhole,
  Megaphone,
  Settings,
  SlidersHorizontal,
  UsersRound,
  type LucideIcon,
} from 'lucide-react'
import { useSyncExternalStore, type ReactNode } from 'react'

import type { MessageId } from '@shared/i18n/message-ids'
import { pagePath } from '@shared/routing/page-routes'
import type { PageRouteMeta } from '@shared/routing/route-meta'

import { useT } from '../i18n'
import { RouteLink } from '../route-link'
import { useAppServices } from '../services'
import { AuthGate } from './AuthGate'
import { BrandMark } from './BrandMark'
import { PreferencesControl } from './PreferencesControl'

interface NavItem {
  key: string
  to: string
  labelKey: MessageId
  icon: LucideIcon
}

function navItems(isAccessKey: boolean): readonly NavItem[] {
  // Schedule is the single model entry for both principals; the retired
  // models page no longer gets a nav slot.
  const shared: NavItem[] = [
    { key: 'home', to: pagePath('home'), labelKey: 'shell.home', icon: Home },
    {
      key: 'schedule',
      to: pagePath('schedule'),
      labelKey: 'shell.schedule',
      icon: SlidersHorizontal,
    },
    { key: 'monitor', to: pagePath('monitor'), labelKey: 'shell.monitor', icon: Activity },
    { key: 'logs', to: pagePath('logs'), labelKey: 'shell.logs', icon: FileText },
  ]
  if (isAccessKey) return shared
  return [
    shared[0]!,
    { key: 'groups', to: pagePath('groups'), labelKey: 'shell.groups', icon: UsersRound },
    {
      key: 'announcements',
      to: pagePath('announcements'),
      labelKey: 'nav.announcements',
      icon: Megaphone,
    },
    shared[1]!,
    shared[2]!,
    shared[3]!,
    { key: 'settings', to: pagePath('settings'), labelKey: 'shell.settings', icon: Settings },
  ]
}

function MobileNavItems({
  items,
  activeKey,
  onNavigate,
}: {
  items: readonly NavItem[]
  activeKey?: string
  onNavigate?: () => void
}) {
  const t = useT()
  return (
    <VStack as="nav" gap={1} aria-label={t('shell.primaryNavigation')}>
      <Text as="p" display="block" type="label" color="secondary">
        {t('shell.primaryNavigation')}
      </Text>
      {items.map((item) => {
        const active = item.key === activeKey
        return (
          <RouteLink
            key={item.key}
            to={item.to}
            aria-current={active ? 'page' : undefined}
            onClick={onNavigate}
          >
            <HStack align="center" justify="between" gap={2} paddingBlock={1.5} paddingInline={2}>
              <Text as="span" weight={active ? 'semibold' : undefined} color={active ? 'accent' : 'primary'}>
                {t(item.labelKey)}
              </Text>
              {active && <Icon icon={Check} size="sm" />}
            </HStack>
          </RouteLink>
        )
      })}
    </VStack>
  )
}

export function AuthedShell({
  pageName,
  meta,
  children,
}: {
  pageName?: string
  meta?: PageRouteMeta
  children: ReactNode
}) {
  const services = useAppServices()
  const session = services.authSession
  const state = useSyncExternalStore(session.subscribe, session.getState)
  const router = useRouter()
  const t = useT()
  const isAccessKey = state.principalType === 'access_key'
  const items = navItems(isAccessKey)
  const currentItem = items.find((item) => item.key === meta?.primaryNav)

  async function logout(): Promise<void> {
    const recovery = services.importRecovery
    const unsavedChanges = services.unsavedChanges
    if (pageName === 'import') {
      recovery.clear()
      await navigateWithoutPrompt(unsavedChanges, () => {
        session.clear()
        return router.navigate({ href: pagePath('login'), replace: true })
      })
      return
    }
    await router.navigate({ href: pagePath('login'), replace: true })
    recovery.clear()
    session.clear()
  }

  return (
    <AuthGate adminOnly={meta?.adminOnly === true}>
      <VisuallyHidden>
        <Link href="#main-content">{t('shell.skip')}</Link>
      </VisuallyHidden>
      <AppShell
        variant="section"
        height="auto"
        contentPadding={0}
        mobileNav={{ hasToggle: false, breakpoint: 'md' }}
        sideNav={
          <SideNav
            data-testid="desktop-sidebar"
            header={
              <RouteLink
                to={pagePath('home')}
                aria-label={`${t('common.appName')} · ${t('shell.home')}`}
              >
                <HStack align="center" gap={2} paddingBlock={2} paddingInline={2}>
                  <BrandMark size={24} />
                  <Text as="span" weight="semibold">
                    {t('common.appName')}
                  </Text>
                </HStack>
              </RouteLink>
            }
          >
            <VStack
              as="nav"
              data-testid="desktop-nav"
              aria-label={t('shell.primaryNavigation')}
              gap={1}
              paddingInline={2}
            >
              {items.map((item) => {
                const active = meta?.primaryNav === item.key
                return (
                  <RouteLink
                    key={item.key}
                    to={item.to}
                    aria-current={active ? 'page' : undefined}
                  >
                    <HStack align="center" gap={3} paddingBlock={2} paddingInline={3}>
                      <Icon icon={item.icon} size="sm" />
                      <Text
                        as="span"
                        weight={active ? 'semibold' : undefined}
                        color={active ? 'accent' : 'secondary'}
                      >
                        {t(item.labelKey)}
                      </Text>
                    </HStack>
                  </RouteLink>
                )
              })}
            </VStack>
          </SideNav>
        }
        topNav={
          <TopNav
            label={t('shell.primaryNavigation')}
            heading={
              <HStack align="center" gap={3}>
                <RouteLink
                  to={pagePath('home')}
                  aria-label={`${t('common.appName')} · ${t('shell.home')}`}
                >
                  <HStack align="center" gap={2}>
                    <BrandMark size={24} />
                    <Text as="span" weight="semibold">
                      {t('common.appName')}
                    </Text>
                  </HStack>
                </RouteLink>
                {currentItem && (
                  <Text as="span" weight="semibold">
                    {t(currentItem.labelKey)}
                  </Text>
                )}
                {isAccessKey && (
                  <Tooltip content={t('shell.accessKeyReadOnlyDescription')}>
                    <Badge
                      variant="neutral"
                      icon={<Icon icon={LockKeyhole} size="xsm" />}
                      label={t('shell.accessKeyReadOnly')}
                    />
                  </Tooltip>
                )}
              </HStack>
            }
            endContent={
              <HStack align="center" gap={2}>
                {!isAccessKey && (
                  <RouteLink to={pagePath('import')} aria-label={t('shell.import')}>
                    <HStack align="center" gap={1.5} paddingBlock={1} paddingInline={2}>
                      <Icon icon={KeyRound} size="sm" />
                      <Text as="span" type="supporting" weight="semibold">
                        {t('shell.import')}
                      </Text>
                    </HStack>
                  </RouteLink>
                )}
                <PreferencesControl
                  triggerLabel={t('shell.menu')}
                  showSignOut
                  mobileNav={<MobileNavItems items={items} activeKey={meta?.primaryNav} />}
                  onSignOut={() => void logout()}
                />
              </HStack>
            }
          />
        }
      >
        <VStack as="main" id="main-content" tabIndex={-1} width="100%" maxWidth={1600}>
          {children}
        </VStack>
      </AppShell>
    </AuthGate>
  )
}

export function PublicShell({ children }: { children: ReactNode }) {
  const t = useT()
  return (
    <>
      <VisuallyHidden>
        <Link href="#main-content">{t('shell.skip')}</Link>
      </VisuallyHidden>
      <AppShell
        variant="section"
        height="auto"
        contentPadding={0}
        mobileNav={false}
        topNav={
          <TopNav
            label={t('shell.primaryNavigation')}
            heading={
              <RouteLink
                to={pagePath('home')}
                aria-label={`${t('common.appName')} · ${t('shell.home')}`}
              >
                <HStack align="center" gap={2}>
                  <BrandMark size={24} />
                  <Text as="span" weight="semibold">
                    {t('common.appName')}
                  </Text>
                </HStack>
              </RouteLink>
            }
            endContent={<PreferencesControl />}
          />
        }
      >
        <VStack as="main" id="main-content" tabIndex={-1} width="100%">
          {children}
        </VStack>
      </AppShell>
    </>
  )
}
