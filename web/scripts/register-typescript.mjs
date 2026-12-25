import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { fileURLToPath } from 'node:url'
import ts from '@typescript/typescript6'

registerHooks({
  load(url, context, nextLoad) {
    if (!url.startsWith('file://')) return nextLoad(url, context)
    const cleanUrl = url.split(/[?#]/, 1)[0]
    if (!cleanUrl.endsWith('.ts')) return nextLoad(url, context)

    const filePath = fileURLToPath(cleanUrl)
    const source = readFileSync(filePath, 'utf8')
    const output = ts.transpileModule(source, {
      fileName: filePath,
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
      reportDiagnostics: true,
    })
    const errors = output.diagnostics.filter(
      ({ category }) => category === ts.DiagnosticCategory.Error,
    )
    if (errors.length > 0) {
      throw new SyntaxError(
        errors.map((error) => ts.flattenDiagnosticMessageText(error.messageText, '\n')).join('\n'),
      )
    }

    return { format: 'module', source: output.outputText, shortCircuit: true }
  },
})
