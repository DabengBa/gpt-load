import assert from 'node:assert/strict'
import test from 'node:test'
import { createSectionNavigationController } from '../src/shared/controllers/section-navigation.ts'

void test('selection updates subscribers and scrolls using explicit and reduced-motion behavior', (t) => {
  const calls: unknown[] = []
  const oldWindow = globalThis.window
  const oldDocument = globalThis.document
  t.after(() => {
    Object.assign(globalThis, { window: oldWindow, document: oldDocument })
  })
  Object.assign(globalThis, {
    window: { matchMedia: () => ({ matches: true }) },
    document: {
      getElementById: (id: string) => ({
        scrollIntoView: (options: unknown) => calls.push([id, options]),
      }),
    },
  })
  const controller = createSectionNavigationController({ ids: ['one', 'two'] })
  const seen: string[] = []
  const unsubscribe = controller.subscribe(() => seen.push(controller.getActiveSection()))
  controller.selectSection('two')
  controller.selectSection('two', 'smooth')
  unsubscribe()
  controller.selectSection('one', 'auto')
  assert.deepEqual(seen, ['two'])
  assert.deepEqual(calls, [
    ['two', { behavior: 'auto', block: 'start' }],
    ['two', { behavior: 'smooth', block: 'start' }],
    ['one', { behavior: 'auto', block: 'start' }],
  ])
})
