import { spawnSync } from 'node:child_process'
import { constants as osConstants } from 'node:os'
import { fileURLToPath } from 'node:url'

const webRoot = fileURLToPath(new URL('..', import.meta.url))
const oxlintBin = fileURLToPath(new URL('../node_modules/oxlint/bin/oxlint', import.meta.url))

const checks = [
  {
    name: 'oxlint',
    command: process.execPath,
    args: [oxlintBin, '--type-aware', '--type-check', '--deny-warnings'],
  },
  {
    name: 'verify-i18n-icu',
    command: process.execPath,
    args: ['scripts/verify-i18n-icu.mjs'],
  },
  {
    name: 'verify-theme-build',
    command: process.execPath,
    args: ['scripts/verify-theme-build.mjs'],
  },
]

const results = []
for (const check of checks) {
  console.log(`\n==> [lint] ${check.name}`)
  const result = spawnSync(check.command, check.args, {
    cwd: webRoot,
    stdio: 'inherit',
  })
  if (result.error) {
    console.error(`[lint] ${check.name} failed to start:`, result.error.message)
    results.push({ name: check.name, status: 1 })
    continue
  }
  if (result.signal) {
    const signalNumber = osConstants.signals[result.signal] ?? 0
    const exitCode = signalNumber > 0 ? 128 + signalNumber : 1
    console.error(`[lint] ${check.name} terminated by signal ${result.signal}`)
    process.exit(exitCode)
  }
  results.push({ name: check.name, status: result.status ?? 1 })
}

const failed = results.filter((item) => item.status !== 0)
console.log('\n==> [lint] summary')
for (const item of results) {
  console.log(`  ${item.status === 0 ? 'PASS' : 'FAIL'} ${item.name} (exit ${item.status})`)
}

process.exit(failed.length === 0 ? 0 : 1)
