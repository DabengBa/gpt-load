import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'

// web/ is the parent of scripts/, used as vite root so the '@' alias resolves.
const WEB_ROOT = fileURLToPath(new URL('..', import.meta.url))

import { cases as firstCases } from './log-format-cases-first.mjs'
import { cases as secondCases } from './log-format-cases-second.mjs'

const CASES = [...firstCases, ...secondCases]


function createTranslator(messages) {
  return (key, named = {}) => {
    let node = messages
    for (const part of key.split('.')) {
      node = node?.[part]
    }
    if (typeof node !== 'string') throw new Error(`missing message: ${key}`)
    return node.replace(/\{(\w+)\}/gu, (_, name) => String(named[name] ?? `{${name}}`))
  }
}

const DASHBOARD_KEYS = [
  'monitor.logs.drawer.keyReason',
  'monitor.logs.drawer.keyReasonFromAttempt',
  'monitor.logs.drawer.requestErrorCode',
  'monitor.logs.drawer.gatewayAction',
  'monitor.logs.drawer.attemptDetails',
  'monitor.logs.responseTooltip.status',
  'monitor.logs.responseTooltip.attempts',
  'monitor.logs.responseTooltip.reason',
  'monitor.logs.responseTooltip.errorCode',
]

// 三套文案必须同时提供新键，否则侧栏会回退到键名。
function checkLabelParity(messagesByLocale) {
  const missing = []
  for (const [locale, messages] of Object.entries(messagesByLocale)) {
    const translate = createTranslator(messages)
    for (const key of DASHBOARD_KEYS) {
      try {
        if (translate(key, { sequence: 1 }).trim() === '') missing.push(`${locale}:${key}`)
      } catch {
        missing.push(`${locale}:${key}`)
      }
    }
  }
  return missing
}

async function main() {
  const server = await createServer({
    root: WEB_ROOT,
    server: { middlewareMode: true },
    appType: 'custom',
    logLevel: 'error',
  })

  let failed = 0
  try {
    let format
    try {
      format = await server.ssrLoadModule('/src/shared/domain/monitor/log-format.ts')
    } catch (err) {
      console.log(`FAIL  module load: ${err instanceof Error ? err.message : String(err)}`)
      return 1
    }

    const localeNames = ['zh-CN', 'en-US']
    const messagesByLocale = {}
    for (const locale of localeNames) {
      const module = await server.ssrLoadModule(`/src/shared/i18n/locales/${locale}/monitor.ts`)
      messagesByLocale[locale] = module.default
    }
    const context = { translate: createTranslator(messagesByLocale['zh-CN']) }

    for (const testCase of CASES) {
      let actual
      try {
        actual = testCase.run(format, context)
      } catch (err) {
        failed++
        console.log(
          `FAIL  ${testCase.name}: threw ${err instanceof Error ? err.message : String(err)}`,
        )
        continue
      }
      const ok = JSON.stringify(actual) === JSON.stringify(testCase.expect)
      if (ok) {
        console.log(`PASS  ${testCase.name}`)
      } else {
        failed++
        console.log(
          `FAIL  ${testCase.name}: expected=${JSON.stringify(testCase.expect)} actual=${JSON.stringify(actual)}`,
        )
      }
    }

    const missingLabels = checkLabelParity(messagesByLocale)
    if (missingLabels.length === 0) {
      console.log('PASS  first-screen labels exist in zh-CN and en-US')
    } else {
      failed++
      console.log(`FAIL  missing first-screen labels: ${missingLabels.join(', ')}`)
    }
  } finally {
    await server.close()
  }

  return failed
}

const failed = await main()
if (failed > 0) {
  console.log(`\n${failed} log-sidebar case(s) failed`)
  process.exitCode = 1
} else {
  console.log(`\nall ${CASES.length} log-format cases and the label parity check passed`)
}

// The stylex unplugin keeps worker handles alive after server.close();
// exit explicitly so the contract verdict does not hang the gate.
process.exit(process.exitCode ?? 0)
