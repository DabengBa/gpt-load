import { readFileSync } from 'node:fs'
import { createRequire, registerHooks } from 'node:module'
import { fileURLToPath, pathToFileURL } from 'node:url'

const require = createRequire(import.meta.url)
const vitePackagePath = require.resolve('vite/package.json')
const { transformSync } = await import(
  pathToFileURL(require.resolve('rolldown/utils', { paths: [vitePackagePath] })).href
)

registerHooks({
  load(url, context, nextLoad) {
    if (!url.startsWith('file://')) return nextLoad(url, context)
    const cleanUrl = url.split(/[?#]/, 1)[0]
    if (!cleanUrl.endsWith('.ts')) return nextLoad(url, context)

    const filePath = fileURLToPath(cleanUrl)
    const source = readFileSync(filePath, 'utf8')
    const output = transformSync(filePath, source, { lang: 'ts' })
    if (output.errors.length > 0) {
      throw new SyntaxError(output.errors.map((error) => error.message).join('\n'))
    }

    return { format: 'module', source: output.code, shortCircuit: true }
  },
})
