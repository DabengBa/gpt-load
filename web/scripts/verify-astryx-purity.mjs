import { readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

import { scanBuilt } from '../node_modules/@astryxdesign/cli/api/doctor/built-checks.mjs'

const scriptDir = dirname(fileURLToPath(import.meta.url))
const webRoot = resolve(scriptDir, '..')
const baselinePath = resolve(scriptDir, 'astryx-purity-baseline.json')

const update = process.argv.includes('--update')
const scan = scanBuilt(webRoot, [])

if (scan.unread > 0 || scan.truncated) {
  console.error(
    `Astryx purity scan incomplete: unread=${scan.unread}, truncated=${scan.truncated}` +
      (scan.unreadFiles?.length ? ` (${scan.unreadFiles.join(', ')})` : ''),
  )
  process.exit(1)
}

const byCategory = {
  'Astryx components': 0,
  Icons: 0,
  Styling: 0,
}

const strictCounts = {
  iconLibrary: 0,
  rawSvg: 0,
  rawInlineStyle: 0,
  rawClassName: 0,
  rawInput: 0,
  rawTable: 0,
  rawList: 0,
  rawAnchor: 0,
  rawButton: 0,
  rawParagraph: 0,
  rawDiv: 0,
  rawSpan: 0,
  disallowedStylesheetImport: 0,
}

const allowedStyleImports = new Set(['src/frontends/astryx/entry.css'])

function isAllowedStyleImport(importerFile, specifier) {
  if (allowedStyleImports.has(specifier)) return true
  if (!importerFile || !specifier) return false
  const resolved = resolve(dirname(resolve(webRoot, importerFile)), specifier)
  return resolved === resolve(webRoot, 'src/frontends/astryx/entry.css')
}

for (const f of scan.findings) {
  byCategory[f.category] = (byCategory[f.category] ?? 0) + 1
  if (f.category === 'Icons') {
    if (f.message.includes('raw `<svg>`')) strictCounts.rawSvg++
    else strictCounts.iconLibrary++
  } else if (f.category === 'Styling') {
    if (f.message.includes('an inline `style`')) strictCounts.rawInlineStyle++
    else if (f.message.includes('a `className`')) strictCounts.rawClassName++
    else if (f.message.includes('imports the stylesheet')) {
      const m = f.message.match(/imports the stylesheet `([^`]+)`/)
      const specifier = m ? m[1] : ''
      if (!isAllowedStyleImport(f.file, specifier)) strictCounts.disallowedStylesheetImport++
    }
  } else if (f.category === 'Astryx components') {
    if (f.message.includes('raw `<input>`')) strictCounts.rawInput++
    else if (/raw `<(table|thead|tbody|tfoot|tr|th|td)>`/.test(f.message)) strictCounts.rawTable++
    else if (/raw `<(ul|ol|li)>`/.test(f.message)) strictCounts.rawList++
    else if (f.message.includes('raw `<a>`')) strictCounts.rawAnchor++
    else if (f.message.includes('raw `<button>`')) strictCounts.rawButton++
    else if (f.message.includes('raw `<p>`')) strictCounts.rawParagraph++
    else if (f.message.includes('raw `<div>`')) strictCounts.rawDiv++
    else if (f.message.includes('raw `<span>`')) strictCounts.rawSpan++
  }
}

const current = {
  total: scan.findings.length,
  byCategory,
  strictZero: strictCounts,
}

if (update) {
  const nonZeroStrict = Object.entries(current.strictZero).filter(([, count]) => count > 0)
  if (nonZeroStrict.length > 0) {
    console.error('Refusing to update baseline with non-zero strict rules:')
    for (const [rule, count] of nonZeroStrict) console.error(`  - ${rule}: ${count}`)
    process.exit(1)
  }
  writeFileSync(baselinePath, `${JSON.stringify(current, null, 2)}\n`, 'utf8')
  console.log(`Updated astryx-purity baseline: total=${current.total}`, current.byCategory)
  process.exit(0)
}

const baseline = JSON.parse(readFileSync(baselinePath, 'utf8'))
const failures = []

if (current.total > baseline.total) {
  failures.push(`total findings regressed: ${current.total} > baseline ${baseline.total}`)
}

for (const [cat, limit] of Object.entries(baseline.byCategory)) {
  const actual = current.byCategory[cat] ?? 0
  if (actual > limit) {
    failures.push(`category "${cat}" regressed: ${actual} > baseline ${limit}`)
  }
}

for (const [rule, actual] of Object.entries(current.strictZero)) {
  if (actual > 0) {
    failures.push(`strict rule "${rule}" violated: ${actual} > 0`)
  }
}

if (failures.length > 0) {
  console.error('Astryx purity ratchet FAILED:')
  for (const msg of failures) console.error(`  - ${msg}`)
  console.error('Run `pnpm exec astryx doctor --built .` to inspect findings.')
  process.exit(1)
}

console.log(
  `Astryx purity ratchet PASSED: total=${current.total}/${baseline.total} ` +
    `(components=${current.byCategory['Astryx components']}/${baseline.byCategory['Astryx components']}, ` +
    `icons=${current.byCategory.Icons}/${baseline.byCategory.Icons}, ` +
    `styling=${current.byCategory.Styling}/${baseline.byCategory.Styling})`,
)
