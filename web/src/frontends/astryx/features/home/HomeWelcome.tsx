import * as stylex from '@stylexjs/stylex'
import { Button, Icon, Heading, VStack, Text } from '@astryxdesign/core'
import { ArrowRight, CircleCheck, KeyRound } from 'lucide-react'

import type { HomeBaseDto } from '@shared/control/resources/home'
import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import type { MessageId } from '@shared/i18n/message-ids'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { HomeReleaseUpdateLink } from './home-chrome'

const NARROW = '@media (max-width: 860px)'
const TIGHT = '@media (max-width: 560px)'

const styles = stylex.create({
  welcome: {
    minWidth: 0,
  },
  header: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) auto',
      [NARROW]: '1fr',
    },
    minHeight: 72,
    alignItems: {
      default: 'center',
      [NARROW]: 'start',
    },
    gap: 36,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-control)',
    paddingBottom: 'var(--space-5)',
  },
  titleRow: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    gap: 'var(--space-1)',
  },
  title: {
    maxWidth: 'none',
    margin: 0,
    fontFamily: 'var(--font-serif)',
    fontSize: 'var(--title-lede)',
    fontWeight: 500,
    letterSpacing: '-0.015em',
    lineHeight: 'var(--line-compact)',
  },
  action: {
    whiteSpace: 'nowrap',
    justifySelf: {
      default: 'auto',
      [NARROW]: 'start',
    },
  },
  guide: {
    paddingTop: 28,
  },
  description: {
    maxWidth: '45rem',
    marginTop: 0,
    marginBottom: 24,
    marginInline: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-body)',
    lineHeight: 'var(--line-relaxed)',
  },
  guideHeader: {
    display: 'flex',
    alignItems: {
      default: 'baseline',
      [TIGHT]: 'start',
    },
    flexDirection: {
      default: 'row',
      [TIGHT]: 'column',
    },
    justifyContent: 'space-between',
    gap: {
      default: 'var(--space-4)',
      [TIGHT]: 3,
    },
    marginBottom: 10,
  },
  guideTitle: {
    margin: 0,
    fontFamily: 'var(--font-serif)',
    fontSize: 'var(--title-section)',
    fontWeight: 500,
  },
  estimate: {
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
  },
  steps: {
    display: 'grid',
    margin: 0,
    padding: 0,
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    listStyle: 'none',
  },
  step: {
    display: 'grid',
    gridTemplateColumns: {
      default: '46px minmax(0, 1fr) auto',
      [TIGHT]: '34px minmax(0, 1fr)',
    },
    gap: 14,
    alignItems: 'center',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingTop: 17,
    paddingBottom: 17,
    paddingInline: 4,
  },
  stepNumber: {
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
  },
  stepTitle: {
    margin: 0,
    fontSize: 'var(--text-md)',
    fontWeight: 600,
  },
  stepDescription: {
    margin: 0,
    marginTop: 3,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
    lineHeight: 1.6,
  },
  stepArrow: {
    color: 'var(--color-text-faint)',
    display: {
      default: 'block',
      [TIGHT]: 'none',
    },
  },
  note: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: 'var(--space-2)',
    margin: '18px 0 0',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
    paddingTop: 11,
    paddingBottom: 11,
    paddingInline: 13,
    fontSize: 'var(--text-sm)',
    lineHeight: 1.6,
  },
  noteIcon: {
    flex: 'none',
    marginTop: 1,
    color: 'var(--color-success)',
  },
})

const stepIds = [1, 2, 3] as const

export function HomeWelcome({
  base,
  update,
}: {
  base: HomeBaseDto
  update: ReleaseUpdateDto | null
}) {
  const t = useT()

  return (
    <section {...stylex.props(styles.welcome)} aria-labelledby="home-title">
      <VStack as="header" xstyle={styles.header}>
        <Text as="div" type="inherit" display="block" xstyle={styles.titleRow}>
          <Heading level={1} id="home-title" xstyle={styles.title}>
            {t('home.ledger.welcomeTitle')}
          </Heading>
          {update !== null && (
            <HomeReleaseUpdateLink currentVersion={base.version} update={update} />
          )}
        </Text>
        <Button
          variant="primary"
          label={t('home.ledger.importCredentials')}
          icon={<Icon icon={KeyRound} size="sm" />}
          xstyle={styles.action}
          onClick={() =>
            // The import route is classic-owned: document navigation so the
            // server-side frontend selection runs.
            window.location.assign(`${pagePath('import')}?mode=new`)
          }
        />
      </VStack>

      <section {...stylex.props(styles.guide)} aria-labelledby="home-welcome-guide-title">
        <Text as="p" display="block" xstyle={styles.description}>
          {t('home.ledger.welcomeDescription')}
        </Text>
        <Text as="div" type="inherit" display="block" xstyle={styles.guideHeader}>
          <Heading level={2} id="home-welcome-guide-title" xstyle={styles.guideTitle}>
            {t('home.ledger.welcomeGuideTitle')}
          </Heading>
          <Text as="span" type="inherit" xstyle={styles.estimate}>{t('home.ledger.welcomeEstimatedTime')}</Text>
        </Text>
        <VStack as="ol" xstyle={styles.steps}>
          {stepIds.map((step) => (
            <VStack as="li" key={step} xstyle={styles.step}>
              <Text as="span" type="inherit" xstyle={styles.stepNumber} aria-hidden="true">
                0{step}
              </Text>
              <Text as="div" type="inherit" display="block">
                <Heading level={3} xstyle={styles.stepTitle}>
                  {t(`home.ledger.welcomeStep${step}Title` as MessageId)}
                </Heading>
                <Text as="p" display="block" xstyle={styles.stepDescription}>
                  {t(`home.ledger.welcomeStep${step}Description` as MessageId)}
                </Text>
              </Text>
              <Icon icon={ArrowRight} xstyle={styles.stepArrow} size="sm" />
            </VStack>
          ))}
        </VStack>
        <Text as="p" display="block" xstyle={styles.note}>
          <Icon icon={CircleCheck} xstyle={styles.noteIcon} size="sm" />
          {t('home.ledger.welcomeSecurityNote')}
        </Text>
      </section>
    </section>
  )
}
