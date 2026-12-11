import { cases as firstCases } from './log-format-cases-first.mjs'
import { cases as secondCases } from './log-format-cases-second.mjs'
import * as format from '../src/shared/domain/monitor/log-format.ts'
import zhCN from '../src/shared/i18n/locales/zh-CN/monitor.ts'
import enUS from '../src/shared/i18n/locales/en-US/monitor.ts'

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

let failed = 0
const messagesByLocale = { 'zh-CN': zhCN, 'en-US': enUS }
const context = { translate: createTranslator(messagesByLocale['zh-CN']) }

for (const testCase of CASES) {
  let actual
  try {
    actual = testCase.run(format, context)
  } catch (err) {
    failed++
    console.log(`FAIL  ${testCase.name}: threw ${err instanceof Error ? err.message : String(err)}`)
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

if (failed > 0) {
  console.log(`\n${failed} log-sidebar case(s) failed`)
  process.exitCode = 1
} else {
  console.log(`\nall ${CASES.length} log-format cases and the label parity check passed`)
}
