import assert from 'node:assert/strict'
import test from 'node:test'

import { createToastController } from '../src/shared/controllers/toast.ts'

interface TimerRecord {
  callback: () => void
  duration: number
  cleared: boolean
}

function createTimerHarness() {
  const timers = new Map<number, TimerRecord>()
  let nextTimerId = 1
  return {
    timers,
    deps: {
      setTimer(callback: () => void, duration: number): number {
        const id = nextTimerId++
        timers.set(id, { callback, duration, cleared: false })
        return id
      },
      clearTimer(id: number): void {
        const timer = timers.get(id)
        if (timer !== undefined) timer.cleared = true
      },
    },
  }
}

function liveTimers(timers: Map<number, TimerRecord>): TimerRecord[] {
  return [...timers.values()].filter((timer) => !timer.cleared)
}

void test('show replaces the single toast and notifies subscribers', () => {
  const harness = createTimerHarness()
  const controller = createToastController(harness.deps)
  const seen: string[] = []
  const unsubscribe = controller.subscribe(() => {
    seen.push(controller.getCurrent()?.message ?? 'none')
  })

  controller.show({ message: 'first', tone: 'info', duration: 1_000 })
  const first = controller.getCurrent()
  assert.equal(first?.id, 1)
  assert.equal(first?.message, 'first')
  assert.equal(first?.tone, 'info')
  assert.equal(harness.timers.get(1)?.duration, 1_000)

  controller.show({ message: 'second', tone: 'danger', duration: 2_000 })
  const second = controller.getCurrent()
  assert.equal(second?.id, 2)
  assert.equal(second?.message, 'second')
  assert.equal(second?.tone, 'danger')
  assert.equal(harness.timers.get(1)?.cleared, true)
  assert.equal(liveTimers(harness.timers).length, 1)
  assert.equal(harness.timers.get(2)?.duration, 2_000)
  assert.deepEqual(seen, ['first', 'second'])

  unsubscribe()
  controller.show({ message: 'third' })
  assert.deepEqual(seen, ['first', 'second'])
})

void test('a late stale timer neither closes the replacement nor forgets the active timer', () => {
  const harness = createTimerHarness()
  const controller = createToastController(harness.deps)

  controller.show({ message: 'stale', duration: 500 })
  const staleTimer = harness.timers.get(1)
  assert.ok(staleTimer)
  controller.show({ message: 'replacement', duration: 900 })
  const activeTimer = harness.timers.get(2)
  assert.ok(activeTimer)

  staleTimer.callback()
  assert.equal(controller.getCurrent()?.message, 'replacement')

  controller.dismiss()
  assert.equal(controller.getCurrent(), null)
  assert.equal(activeTimer.cleared, true)
})

void test('auto expiry closes only the toast whose timer fired', () => {
  const harness = createTimerHarness()
  const controller = createToastController(harness.deps)
  const seen: string[] = []
  controller.subscribe(() => {
    seen.push(controller.getCurrent()?.message ?? 'none')
  })

  controller.show({ message: 'expiring', duration: 250 })
  const timer = harness.timers.get(1)
  assert.ok(timer)
  timer.callback()

  assert.equal(controller.getCurrent(), null)
  assert.deepEqual(seen, ['expiring', 'none'])
})

void test('manual dismiss and dispose clear the active timer and listeners', () => {
  const harness = createTimerHarness()
  const controller = createToastController(harness.deps)
  let notifications = 0
  controller.subscribe(() => {
    notifications += 1
  })

  controller.show({ message: 'manual', tone: 'danger', duration: 3_000 })
  const firstTimer = harness.timers.get(1)
  assert.ok(firstTimer)
  controller.dismiss()
  assert.equal(firstTimer.cleared, true)
  assert.equal(controller.getCurrent(), null)

  controller.show({ message: 'disposed', duration: 4_000 })
  const secondTimer = harness.timers.get(2)
  assert.ok(secondTimer)
  controller.dispose()
  assert.equal(secondTimer.cleared, true)
  const before = notifications
  controller.show({ message: 'after dispose' })
  assert.equal(notifications, before)
})
