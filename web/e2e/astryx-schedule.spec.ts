import { mkdir, writeFile } from 'node:fs/promises'

import { expect, test, type Locator, type Page } from '@playwright/test'
import { mockGroupModels } from './fixtures/group-models-mock'

// Phase 3 schedule-domain coverage for the Astryx entry: index loading and
// model context, detail table rendering, draft → PATCH round trip, revision
// conflict handling, probe affordances, recovery, error states, access_key
// exclusion, and canonical query behavior (schedule_model / schedule_row /
// schedule_group / schedule_draft).

const adminKey = 'e2e-admin-key'

test('configured share bars match displayed values and retain compact accessible actions', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.groups[0]!.entries[0]!.configured_share = 0.33334
      detail.groups[0]!.entries.push({
        ...entry('entry-extra', 'model-extra', 100),
        configured_share: 0.66666,
        effective_share: 0,
      })
      return detail
    },
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await waitForScheduleDetailReady(page)
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 })
      const first = rows(page).filter({ hasText: 'model-a' })
      const disabled = rows(page).filter({ hasText: 'secondary group' })
      const track = first.locator('[data-share-track]')
      const fill = first.locator('[data-share-fill]')
      await expect(first.getByRole('cell').nth(4)).toContainText('33.3%')
      await expect(track).toHaveAttribute('aria-hidden', 'true')
      const geometry = await track.evaluate((element) => {
        const fill = element.firstElementChild as HTMLElement
        const rect = element.getBoundingClientRect()
        return { height: rect.height, fraction: fill.getBoundingClientRect().width / rect.width }
      })
      expect(geometry.height).toBe(4)
      expect(geometry.fraction).toBeCloseTo(0.333, 2)
      await expect(disabled.locator('[data-share-fill]')).toHaveCSS('width', '0px')
      for (const field of ['priority', 'weight']) {
        const input = first.locator(`input[id^="${field}-"]`)
        await expect(input).toHaveCSS('text-align', 'center')
        await expect(input).toHaveCSS('font-variant-numeric', 'tabular-nums')
        await expect(input).toHaveAccessibleName(new RegExp(`${field} model-a`, 'i'))
        expect((await input.boundingBox())!.height).toBeGreaterThanOrEqual(width < 768 ? 44 : 32)
      }
      const heading = page.locator('[data-priority-group]').first()
      expect((await heading.boundingBox())!.height).toBe(28)
      expect(await heading.evaluate((el) => getComputedStyle(el).backgroundColor)).not.toBe(
        await first.evaluate((el) => getComputedStyle(el).backgroundColor),
      )
      const probe = first.getByRole('button', { name: 'Probe', exact: true })
      await expect(probe).toBeVisible()
      await expect(probe).toHaveCSS('border-top-width', '1px')
      const more = first.getByRole('button', { name: /More model-a/ })
      await more.focus()
      await page.keyboard.press('Enter')
      await expect(page.getByText('0 means unlimited').filter({ visible: true })).toBeVisible()
      await page.keyboard.press('Escape')
      await expect(more).toBeFocused()
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      )
      await page.screenshot({ path: testInfo.outputPath(`share-${theme}-${width}.png`) })
      await expect(fill).toBeVisible()
    }
  }
  const first = rows(page).filter({ hasText: 'model-a' })
  const other = rows(page).filter({ hasText: 'model-extra' })
  await other.locator('input[id^="weight-"]').fill('0')
  await expect(first.getByRole('cell').nth(4)).toContainText('100.0%')
  await expect(first.locator('[data-share-fill]')).toHaveCSS(
    'width',
    await first
      .locator('[data-share-track]')
      .evaluate((el) => `${el.getBoundingClientRect().width}px`),
  )
  await first.locator('input[id^="weight-"]').fill('0')
  await expect(first.getByRole('cell').nth(4)).toContainText('0.0%')
  await expect(first.locator('[data-share-fill]')).toHaveCSS('width', '0px')
})

test('batch probe sends visible fixed-group targets after disabled confirmation', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  const payloads: Array<{ targets: Array<{ group_id: number; model: string }> }> = []
  await page.route('**/api/model-probe', async (route) => {
    const payload = route.request().postDataJSON()
    payloads.push(payload)
    await route.fulfill(
      response({
        results: [
          {
            group_id: 1,
            group_name: 'primary group',
            model: 'model-a',
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 12,
            credential_id: 3,
            credential_label: 'masked',
            recovered: false,
            log_id: null,
            tested_at_ms: 1700000000000,
          },
          {
            group_id: 2,
            group_name: 'secondary group',
            model: 'model-b',
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 13,
            credential_id: 4,
            credential_label: 'masked',
            recovered: false,
            log_id: null,
            tested_at_ms: 1700000000000,
          },
        ].filter((result) => result.group_id === payload.targets[0].group_id),
      }),
    )
  })
  await openSchedule(page, '?schedule_model=worker')
  await page.getByRole('button', { name: 'Probe 2 visible rows' }).click()
  await expect(page.getByRole('button', { name: 'Probe all (2 rows)' })).toBeVisible()
  expect(payloads).toHaveLength(0)
  await page.getByRole('button', { name: 'Probe all (2 rows)' }).click()
  await expect
    .poll(() =>
      payloads.flatMap((payload) => payload.targets).sort((a, b) => a.group_id - b.group_id),
    )
    .toEqual([
      { group_id: 1, model: 'model-a' },
      { group_id: 2, model: 'model-b' },
    ])
  const dialog = page.getByRole('dialog')
  await expect(
    dialog.getByRole('listitem').filter({ hasText: 'primary group · model-a' }),
  ).toContainText('Passed')
  await expect(
    dialog.getByRole('listitem').filter({ hasText: 'secondary group · model-b' }),
  ).toContainText('Passed')
  await expect(dialog.getByRole('button', { name: 'Probe again' })).toHaveCount(0)
})

test('batch results remain in target order as requests finish out of order', async ({ page }) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.groups[0]!.entries.push({
        ...entry('extra', 'model-extra', 100),
        configured_share: 0.5,
        effective_share: 0.5,
      })
      detail.groups[0]!.entries[0]!.configured_share = 0.5
      detail.groups[0]!.entries[0]!.effective_share = 0.5
      return detail
    },
  })
  const releases = new Map<string, () => void>()
  await page.route('**/api/model-probe', async (route) => {
    const target = route.request().postDataJSON().targets[0]
    await new Promise<void>((resolve) => releases.set(target.model, resolve))
    await route.fulfill(
      response({
        results: [
          {
            group_id: target.group_id,
            group_name: target.group_id === 1 ? 'primary group' : 'secondary group',
            model: target.model,
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 12,
            credential_id: 3,
            credential_label: 'masked',
            recovered: false,
            log_id: null,
            tested_at_ms: 1700000000000,
          },
        ],
      }),
    )
  })
  await openSchedule(page, '?schedule_model=worker')
  await page.getByRole('button', { name: 'Probe 3 visible rows' }).click()
  await page.getByRole('button', { name: 'Probe all (3 rows)' }).click()
  await expect.poll(() => releases.size).toBe(3)
  const items = page.getByRole('dialog').getByRole('listitem')
  releases.get('model-b')!()
  await expect(items).toHaveCount(1)
  releases.get('model-extra')!()
  await expect(items).toHaveCount(2)
  await expect(items.nth(0)).toContainText('model-extra')
  await expect(items.nth(1)).toContainText('model-b')
  releases.get('model-a')!()
  await expect(items).toHaveCount(3)
  await expect(items.nth(0)).toContainText('model-a')
  await expect(items.nth(1)).toContainText('model-extra')
  await expect(items.nth(2)).toContainText('model-b')
})

test('reopened retry checks the original model after switching models', async ({ page }) => {
  let disabled = false
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      if (model === 'worker') {
        detail.groups[0]!.enabled = !disabled
        if (disabled) {
          detail.groups[0]!.entries[0]!.configured_share = 0
          detail.groups[0]!.entries[0]!.effective_share = 0
        }
      } else {
        detail.groups = detail.groups.filter((group) => group.group_id !== 1)
      }
      return detail
    },
  })
  const requests: unknown[] = []
  await page.route('**/api/model-probe', async (route) => {
    requests.push(route.request().postDataJSON())
    await route.fulfill(
      response({
        results: [
          {
            group_id: 1,
            group_name: 'primary group',
            model: 'model-a',
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 12,
            credential_id: 3,
            credential_label: 'masked',
            recovered: false,
            log_id: null,
            tested_at_ms: 1700000000000,
          },
        ],
      }),
    )
  })
  await openSchedule(page, '?schedule_model=worker')
  await rows(page)
    .filter({ hasText: 'primary group' })
    .getByRole('button', { name: 'Probe', exact: true })
    .click()
  const dialog = page.getByRole('dialog', { name: 'Model liveness' })
  await expect(dialog.getByRole('button', { name: 'Probe again' })).toBeVisible()
  await dialog.getByRole('button', { name: 'Close' }).last().click()
  disabled = true
  await page
    .getByTestId('schedule-model-list')
    .filter({ visible: true })
    .getByRole('button', { name: 'worker-b' })
    .click()
  await expect(rows(page).filter({ hasText: 'secondary group-b' })).toBeVisible()
  const refreshed = page.waitForResponse(
    (response) =>
      response.url().includes('/api/model-route/schedule/detail?') &&
      new URL(response.url()).searchParams.get('external_model') === 'worker',
  )
  await page.getByRole('button', { name: 'View last probe' }).click()
  await refreshed
  await dialog.getByRole('button', { name: 'Probe again' }).click()
  const confirm = page.getByRole('alertdialog')
  await expect(confirm.getByText('This group is disabled')).toBeVisible()
  expect(requests).toHaveLength(1)
  await confirm.getByRole('button', { name: 'Cancel' }).click()
  expect(requests).toHaveLength(1)
  await dialog.getByRole('button', { name: 'Probe again' }).click()
  await confirm.getByRole('button', { name: 'Probe', exact: true }).click()
  await expect.poll(() => requests.length).toBe(2)
  expect(requests).toEqual([
    { targets: [{ group_id: 1, model: 'model-a' }] },
    { targets: [{ group_id: 1, model: 'model-a' }] },
  ])
})

test('reopened retry of an enabled historical group proceeds normally', async ({ page }) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      if (model === 'worker-b')
        detail.groups = detail.groups.filter((group) => group.group_id !== 1)
      return detail
    },
  })
  let calls = 0
  await page.route('**/api/model-probe', async (route) => {
    calls += 1
    await route.fulfill(
      response({
        results: [
          {
            group_id: 1,
            group_name: 'primary group',
            model: 'model-a',
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 12,
            credential_id: 3,
            credential_label: 'masked',
            recovered: false,
            log_id: null,
            tested_at_ms: 1700000000000,
          },
        ],
      }),
    )
  })
  await openSchedule(page, '?schedule_model=worker')
  await rows(page)
    .filter({ hasText: 'primary group' })
    .getByRole('button', { name: 'Probe', exact: true })
    .click()
  const dialog = page.getByRole('dialog', { name: 'Model liveness' })
  await expect(dialog.getByRole('button', { name: 'Probe again' })).toBeVisible()
  await dialog.getByRole('button', { name: 'Close' }).last().click()
  await page
    .getByTestId('schedule-model-list')
    .filter({ visible: true })
    .getByRole('button', { name: 'worker-b' })
    .click()
  await expect(rows(page).filter({ hasText: 'secondary group-b' })).toBeVisible()
  const refreshed = page.waitForResponse(
    (response) =>
      response.url().includes('/api/model-route/schedule/detail?') &&
      new URL(response.url()).searchParams.get('external_model') === 'worker',
  )
  await page.getByRole('button', { name: 'View last probe' }).click()
  await refreshed
  await expect(
    dialog.getByText('This group remains disabled and does not serve traffic.'),
  ).toHaveCount(0)
  await dialog.getByRole('button', { name: 'Probe again' }).click()
  await expect.poll(() => calls).toBe(2)
  await expect(page.getByRole('alertdialog')).toHaveCount(0)
})

test('batch stop retains completed results and cancels active requests without dispatching the queue', async ({
  page,
}) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      for (let index = 0; index < 5; index += 1) {
        detail.groups[0]!.entries.push(entry(`extra-${index}`, `extra-${index}`, 100))
      }
      for (const item of detail.groups[0]!.entries) {
        item.weight = 100
        item.configured_share = 1 / 6
        item.effective_share = 1 / 6
      }
      return detail
    },
  })
  const started: string[] = []
  let cancelled = 0
  let release!: () => void
  const waiting = new Promise<void>((resolve) => {
    release = resolve
  })
  page.on('requestfailed', (request) => {
    if (request.url().endsWith('/api/model-probe')) cancelled += 1
  })
  await page.route('**/api/model-probe', async (route) => {
    const target = route.request().postDataJSON().targets[0]
    started.push(target.model)
    if (target.model === 'model-a') {
      await route.fulfill(
        response({
          results: [
            {
              group_id: 1,
              group_name: 'primary group',
              model: 'model-a',
              outcome: 'passed',
              reason: null,
              protocol: 'openai-completions',
              route_mode: 'native',
              status_code: 200,
              latency_ms: 12,
              credential_id: 3,
              credential_label: 'masked',
              recovered: false,
              log_id: null,
              tested_at_ms: 1700000000000,
            },
          ],
        }),
      )
    } else {
      await waiting
      await route.abort().catch(() => {})
    }
  })
  await openSchedule(page, '?schedule_model=worker')
  await page.getByRole('button', { name: 'Probe 7 visible rows' }).click()
  await page.getByRole('button', { name: 'Probe all (7 rows)' }).click()
  const dialog = page.getByRole('dialog')
  await expect(
    dialog.getByRole('listitem').filter({ hasText: 'primary group · model-a' }),
  ).toContainText('Passed')
  await expect.poll(() => started.length).toBe(5)
  await dialog.getByRole('button', { name: 'Stop', exact: true }).click()
  await expect.poll(() => cancelled).toBe(4)
  release()
  await expect(dialog.getByText('Stopped. Completed results are kept.')).toBeVisible()
  await expect(dialog.getByText('Probe request failed')).toHaveCount(0)
  await dialog.getByRole('button', { name: 'Close' }).last().click()
  await page.getByRole('button', { name: 'View last probe' }).click()
  await expect(
    dialog.getByRole('listitem').filter({ hasText: 'primary group · model-a' }),
  ).toContainText('Passed')
  expect(started).toHaveLength(5)
})

test('retry single disabled schedule row reconfirms and retains the target', async ({ page }) => {
  await installScheduleRoutes(page)
  const requests: unknown[] = []
  const logs = ['123e4567-e89b-42d3-a456-426614174000', '223e4567-e89b-42d3-a456-426614174000']
  await page.route('**/api/model-probe', async (route) => {
    requests.push(route.request().postDataJSON())
    await route.fulfill(
      response({
        results: [
          {
            group_id: 2,
            group_name: 'secondary group',
            model: 'model-b',
            outcome: 'passed',
            reason: null,
            protocol: 'openai-completions',
            route_mode: 'native',
            status_code: 200,
            latency_ms: 13,
            credential_id: 4,
            credential_label: 'masked',
            recovered: false,
            log_id: logs[requests.length - 1],
            tested_at_ms: 1700000000000,
          },
        ],
      }),
    )
  })
  await openSchedule(page, '?schedule_model=worker')
  await rows(page)
    .filter({ hasText: 'secondary group' })
    .getByRole('button', { name: 'Probe', exact: true })
    .click()
  await page.getByRole('alertdialog').getByRole('button', { name: 'Probe', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Model liveness' })
  await expect(dialog.getByText(logs[0]!)).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Probe again' })).toBeVisible()
  await dialog.getByRole('button', { name: 'Probe again' }).click()
  await page.getByRole('alertdialog').getByRole('button', { name: 'Cancel' }).click()
  await expect(dialog.getByText(logs[0]!)).toBeVisible()
  expect(requests).toHaveLength(1)
  await dialog.getByRole('button', { name: 'Probe again' }).click()
  await page.getByRole('alertdialog').getByRole('button', { name: 'Probe', exact: true }).click()
  await expect(dialog.getByText(logs[1]!)).toBeVisible()
  expect(requests).toEqual([
    { targets: [{ group_id: 2, model: 'model-b' }] },
    { targets: [{ group_id: 2, model: 'model-b' }] },
  ])
})

type SchedulePatch = {
  snapshot_revision: number
  protocol: string
  external_model: string
  operation: string
  updates: Array<{
    group_id: number
    entry_id: string
    weight?: number | null
    priority?: number | null
    concurrency_limit?: number
    enabled?: boolean
    reasoning_effort?: string | null
  }>
}

function envelope(data: unknown) {
  return { code: 0, message: 'OK', data }
}

function response(data: unknown, status = 200) {
  return {
    status,
    contentType: 'application/json',
    body: JSON.stringify(envelope(data)),
  }
}

function conflictResponse() {
  return {
    status: 409,
    contentType: 'application/json',
    body: JSON.stringify({
      code: 'MODEL_ROUTE_SCHEDULE_REVISION_CONFLICT',
      message: 'schedule changed',
      data: null,
    }),
  }
}

function entry(entryID: string, modelID: string, weight: number, priority = 1, override = false) {
  return {
    entry_id: entryID,
    model_id: modelID,
    alias: '',
    weight,
    effective_weight: weight,
    priority,
    concurrency_limit: 0,
    effective_concurrency_limit: 0,
    recovery_state: 4,
    recovery_cycle: 0,
    recovery_occupancy: 0,
    enabled: true,
    circuit_breaker: {
      configured: { blacklist_threshold: null, cooldown_seconds: null },
      effective: { blacklist_threshold: 3, cooldown_seconds: 60 },
      sources: { blacklist_threshold: 'default', cooldown_seconds: 'default' },
    },
    reasoning: {
      configured: override ? 'max' : (null as string | null),
      effective: override ? 'max' : (null as string | null),
      source: override ? 'entry' : 'provider_default',
    },
    runtime: {
      state: 'available',
      cooldown_until_ms: null,
      blacklist_release_at_ms: null,
      failure_count: 0,
      failure_version: 0,
    },
    included: true,
    routable: true,
    reason_code: null as string | null,
    // A lone entry owns its priority tier: internal/control/route_inspect.go
    // `configuredEntryShares` normalizes weight within the priority and skips
    // disabled groups/entries, while applyEffectiveShares only assigns share to
    // routable rows in the lowest active tier.
    configured_share: 1,
    effective_share: 1,
    credentials: [],
  }
}

function detailForModel(externalModel: string) {
  const suffix = externalModel === 'worker-b' ? '-b' : ''
  const firstEntryID = externalModel === 'worker-b' ? 'derived:worker-b#model-a-b' : 'entry-1'
  return {
    observed_at_ms: 1_700_000_000_000,
    snapshot_revision: externalModel === 'worker-b' ? 21 : 11,
    external_model: externalModel,
    protocol: 'openai-completions',
    operation: 'chat_completion',
    route_requirement: 'any',
    access_key: { id: 7, name: 'e2e access key', status: 'active' },
    routable: true,
    reason_code: null,
    groups: [
      {
        group_id: 1,
        group_name: `primary group${suffix}`,
        channel_id: 'openai',
        enabled: true,
        request_count: 10,
        success_rate: 1,
        entries: [entry(firstEntryID, `model-a${suffix}`, 50)],
      },
      {
        group_id: 2,
        group_name: `secondary group${suffix}`,
        channel_id: 'openai',
        enabled: false,
        request_count: 20,
        success_rate: 1,
        // A disabled group neither contributes to nor receives a configured
        // share, and a non-routable row gets no effective share.
        entries: [
          {
            ...entry(`entry-2${suffix}`, `model-b${suffix}`, 50, 1, true),
            configured_share: 0,
            effective_share: 0,
          },
        ],
      },
    ],
  }
}

type PatchOutcome = 'success' | 'error' | 'conflict'

// The access-key surface projects the /api/models collection through the same
// contract as production (summary + catalog + page-consistent pagination).
// A bare `items` payload fails projection, so a retry could never clear the
// error banner.
function emptyModelCollection() {
  return {
    summary: {
      client_model_count: 0,
      upstream_model_count: 0,
      price_count: 0,
      pending_price_count: 0,
      unreferenced_price_count: 0,
    },
    catalog: { available: false, checked_at_ms: 0, successful_fetch_at_ms: 0, error_code: '' },
    items: [],
    pagination: { page: 1, page_size: 10, total_items: 0, total_pages: 0 },
  }
}

test('advanced concurrency saves, reloads, validates and discards incomplete input', async ({
  page,
}) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  const input = page.locator('#concurrency-0')
  await expect(input).toHaveValue('0')
  await expect(page.getByText(/0 means unlimited/).filter({ visible: true })).toBeVisible()
  for (const value of ['', '-1', '1.5', '2147483648']) {
    await input.fill(value)
    await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled()
  }
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Discard changes', exact: true }).click()
  await moreButton(page).click()
  await expect(input).toHaveValue('0')
  await input.fill('2147483647')
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(/schedule_draft=/)
  await page.reload()
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await expect(input).toHaveValue('2147483647')
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]!.updates).toEqual([
    { group_id: 1, entry_id: 'entry-1', concurrency_limit: 2147483647 },
  ])
  await expect(page).not.toHaveURL(/schedule_draft=/)
})

test('advanced concurrency survives a row toggle so one save carries every draft', async ({
  page,
}) => {
  const { patches } = await installScheduleRoutes(page)
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    const detail = detailForModel('worker')
    if (patches.length > 0) {
      detail.snapshot_revision = 12
      detail.groups[0]!.entries[0]!.enabled = false
    }
    await route.fulfill(response(detail))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await page.locator('#concurrency-0').fill('4')
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(/schedule_draft=/)
  await page.locator('#priority-0').fill('3')
  // The row toggle issues its own PATCH; the outstanding concurrency draft must
  // survive the re-render instead of being reposted as a separate update.
  await page
    .getByRole('switch', { name: /^(?:Enable|Disable) entry model-a(?: · primary group)?$/ })
    .click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]!.updates).toEqual([{ group_id: 1, entry_id: 'entry-1', enabled: false }])
  await moreButton(page).click()
  await expect(page.locator('#concurrency-0')).toHaveValue('4')
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => patches.length).toBe(2)
  expect(patches[1]!.updates).toEqual([
    { group_id: 1, entry_id: 'entry-1', priority: 3, concurrency_limit: 4 },
  ])
})

test('advanced concurrency preserves URL draft and input after revision conflict', async ({
  page,
}) => {
  await installScheduleRoutes(page, { patchOutcome: 'conflict' })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await page.locator('#concurrency-0').fill('3')
  await page.keyboard.press('Escape')
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  await moreButton(page).click()
  await expect(page.locator('#concurrency-0')).toHaveValue('3')
  expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
})
type DetailOutcome = 'success' | 'error' | 'empty'

interface ScheduleRoutes {
  readonly patches: SchedulePatch[]
}

async function installScheduleRoutes(
  page: Page,
  options: {
    patchOutcome?: PatchOutcome
    detailOutcome?: DetailOutcome
    projectDetail?: (model: string) => unknown
    principalType?: 'admin' | 'access_key'
  } = {},
): Promise<ScheduleRoutes> {
  const {
    patchOutcome = 'success',
    detailOutcome = 'success',
    projectDetail = detailForModel,
    principalType = 'admin',
  } = options
  await page.addInitScript((key) => {
    window.localStorage.setItem('gpt-load.auth-key', key)
  }, adminKey)

  const patches: SchedulePatch[] = []
  await page.route(
    (url) => url.pathname === '/api' || url.pathname.startsWith('/api/'),
    async (route) => {
      const request = route.request()
      const url = new URL(request.url())

      if (url.pathname === '/api/auth/session') {
        await route.fulfill(response({ authenticated: true, principal_type: principalType }))
        return
      }
      if (url.pathname === '/api/model-route/schedule' && request.method() === 'GET') {
        await route.fulfill(
          response({
            items: [
              {
                external_model: 'worker',
                protocol: 'openai-completions',
                operation: 'chat_completion',
                candidate_count: 2,
                group_count: 2,
                cooled_candidates: 0,
                blacklisted_candidates: 0,
              },
              {
                external_model: 'worker-b',
                protocol: 'openai-completions',
                operation: 'chat_completion',
                candidate_count: 2,
                group_count: 2,
                cooled_candidates: 0,
                blacklisted_candidates: 0,
              },
            ],
          }),
        )
        return
      }
      if (url.pathname === '/api/model-route/schedule/detail') {
        if (detailOutcome === 'error') {
          await route.fulfill(response({}, 500))
          return
        }
        if (detailOutcome === 'empty') {
          await route.fulfill(
            response({
              ...detailForModel(url.searchParams.get('external_model') ?? 'worker'),
              routable: false,
              reason_code: 'no_available_group',
              groups: [],
            }),
          )
          return
        }
        await route.fulfill(
          response(projectDetail(url.searchParams.get('external_model') ?? 'worker')),
        )
        return
      }
      if (url.pathname === '/api/model-route/schedule' && request.method() === 'PATCH') {
        patches.push(request.postDataJSON() as SchedulePatch)
        if (patchOutcome === 'conflict') {
          await route.fulfill(conflictResponse())
        } else if (patchOutcome === 'error') {
          await route.fulfill(response({}, 500))
        } else {
          await route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
        }
        return
      }
      if (url.pathname === '/api/model-route/schedule/recover' && request.method() === 'POST') {
        await route.fulfill(response({ recovered: true }))
        return
      }

      await route.fulfill(response({}, 404))
    },
  )
  return { patches }
}

test.setTimeout(90_000)

test.beforeEach(async ({ page }) => {
  // Most flows use the persistent index. Smaller breakpoints are exercised
  // explicitly below, where the approved design uses a model-switch entry.
  await page.setViewportSize({ width: 1440, height: 900 })
})

async function openSchedule(page: Page, query = ''): Promise<void> {
  // `commit` returns once response headers arrive — the first cold vite
  // transform of the astryx graph outlasts the default navigation timeout.
  await page.goto(`/schedule${query}`, { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({
    timeout: 60_000,
  })
}

async function waitForScheduleDetailReady(page: Page): Promise<void> {
  await page.getByRole('heading', { name: 'Schedule detail' }).waitFor({ timeout: 30_000 })
  await page.getByRole('table', { name: 'Schedule detail' }).waitFor({ timeout: 30_000 })
}

// Locale-agnostic readiness probe for screenshot runs that switch catalogs.
async function waitForScheduleTable(page: Page): Promise<void> {
  await page.locator('table[data-app-table] [data-row-key]').first().waitFor({ timeout: 30_000 })
}

const rows = (page: Page) => page.locator('[data-row-key]')
const rowSelection = (row: Locator) => row.getByRole('cell').first().getByRole('button')

test('current model is shown once across the schedule picker breakpoint', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  for (const width of [1920, 1440, 1439, 900, 390]) {
    await page.setViewportSize({ width, height: 900 })
    const sidebar = page.getByTestId('schedule-model-sidebar')
    const current = page.locator('.schedule-model-desktop-current')
    const compact = page.getByTestId('schedule-model-selector')
    if (width >= 1440) {
      await expect(sidebar.getByRole('button', { name: 'worker', exact: true })).toHaveAttribute(
        'aria-pressed',
        'true',
      )
      await expect(current).toBeHidden()
      await expect(compact).toBeHidden()
    } else {
      await expect(sidebar).toBeHidden()
      await expect(compact).toBeVisible()
      await expect(compact).toContainText('worker')
      await expect(compact).toHaveAccessibleName('Select a model')
    }
    await expect(page.getByRole('heading', { name: 'Schedule detail' })).toBeAttached()
  }
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await waitForScheduleDetailReady(page)
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 900 })
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
      if (width === 390) {
        const metrics = rows(page).first().getByRole('cell').nth(2)
        await expect(metrics).toContainText('Group 24h calls')
        await expect(metrics).toContainText('Group 24h success')
        await expect(page.getByTestId('schedule-model-selector')).toContainText('worker')
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
          width,
        )
      } else {
        await expect(
          page
            .getByTestId('schedule-model-sidebar')
            .getByRole('button', { name: 'worker', exact: true }),
        ).toBeVisible()
        await expect(page.locator('.schedule-model-desktop-current')).toBeHidden()
      }
      await page.screenshot({ path: testInfo.outputPath(`schedule-${width}-${theme}.png`) })
    }
  }
})

test('schedule statistics heading and all header titles are vertically centered', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  const translations = {
    'zh-CN': ['分组 24h', '请求 / 成功率'],
    'en-US': ['Group 24h', 'Calls / Success rate'],
  } as const
  for (const locale of Object.keys(translations) as (keyof typeof translations)[]) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.locale', value), locale)
    await page.reload()
    await waitForScheduleTable(page)
    for (const width of [768, 1200, 1440, 1920]) {
      await page.setViewportSize({ width, height: 900 })
      const headers = page.locator('[data-schedule-candidates] thead th')
      const metrics = headers.nth(2)
      await expect(metrics.locator('span')).toHaveText([...translations[locale]])
      await expect(metrics).toHaveAccessibleName(translations[locale].join(' '))
      const lines = await metrics.locator('span').evaluateAll((elements) =>
        elements.map((element) => {
          const range = document.createRange()
          range.selectNodeContents(element)
          return range.getClientRects().length
        }),
      )
      expect(lines, `${locale} ${width}px: each label occupies one line`).toEqual([1, 1])
      const bounds = await headers.evaluateAll((elements) =>
        elements.map((element) => {
          const range = document.createRange()
          range.selectNodeContents(element)
          const rect = range.getBoundingClientRect()
          return { left: rect.left, right: rect.right }
        }),
      )
      expect(bounds[2]!.left).toBeGreaterThanOrEqual(bounds[1]!.right)
      expect(bounds[2]!.right).toBeLessThanOrEqual(bounds[3]!.left)
      const geometry = await headers.evaluateAll((elements) => {
        const row = elements[0]!.parentElement!
        const rowRect = row.getBoundingClientRect()
        const style = getComputedStyle(row)
        const textRect = (element: Element) => {
          const range = document.createRange()
          range.selectNodeContents(element)
          return range.getBoundingClientRect()
        }
        return {
          paddingTop: parseFloat(style.paddingTop),
          paddingBottom: parseFloat(style.paddingBottom),
          centers: elements.flatMap((element, index) =>
            (index === 3 ? [...element.children] : [element]).map((title) => {
              const rect = textRect(title)
              return Math.abs((rect.top + rect.bottom - rowRect.top - rowRect.bottom) / 2)
            }),
          ),
        }
      })
      expect(geometry.paddingTop).toBe(geometry.paddingBottom)
      for (const center of geometry.centers)
        expect(center, `${locale} ${width}px`).toBeLessThanOrEqual(2)
    }
    await page.screenshot({ path: testInfo.outputPath(`header-${locale}.png`) })
  }
})

test('model picker keeps the search fixed and exposes truncated names in both themes', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  const longName = 'worker-with-a-very-long-unbroken-model-name-for-truncation'
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback()
    await route.fulfill(
      response({
        items: ['worker', longName, ...Array.from({ length: 24 }, (_, i) => `model-${i}`)].map(
          (external_model) => ({
            external_model,
            protocol: 'openai-completions',
            operation: 'chat_completion',
            candidate_count: 2,
            group_count: 2,
            cooled_candidates: 0,
            blacklisted_candidates: 0,
          }),
        ),
      }),
    )
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  const sidebar = page.getByTestId('schedule-model-sidebar')
  const list = sidebar.getByTestId('schedule-model-list')
  const search = sidebar.getByRole('textbox', { name: '对外模型' })
  const selected = list.getByRole('button', { name: 'worker', exact: true })
  const long = list.getByRole('button', { name: longName })
  await expect(selected).toHaveAttribute('aria-pressed', 'true')
  await expect(sidebar.locator('span').filter({ hasText: /^对外模型$/ })).toHaveCount(0)
  await expect(sidebar.getByText('openai-completions', { exact: true })).toHaveCount(0)
  await expect(sidebar.getByText('26', { exact: true })).toHaveCount(0)
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await expect(selected).toBeVisible()
    const metrics = await selected.evaluate((el) => {
      const css = getComputedStyle(el)
      const probe = document.createElement('span')
      probe.style.backgroundColor = 'var(--color-action-soft)'
      el.append(probe)
      const selectedColor = getComputedStyle(probe).backgroundColor
      probe.remove()
      return {
        height: el.getBoundingClientRect().height,
        background: css.backgroundColor,
        selectedColor,
        weight: Number(css.fontWeight),
        shadow: css.boxShadow,
      }
    })
    expect(metrics.height).toBeGreaterThanOrEqual(34)
    expect(metrics.height).toBeLessThanOrEqual(38)
    expect(metrics.background).toBe(metrics.selectedColor)
    expect(metrics.weight).toBeGreaterThanOrEqual(600)
    expect(metrics.shadow).toBe('none')
    const name = long.getByTestId('schedule-model-name')
    await expect(name).toHaveCSS('text-overflow', 'ellipsis')
    expect(await name.evaluate((el) => el.scrollWidth > el.clientWidth)).toBe(true)
    await long.focus()
    await expect(page.getByRole('tooltip').filter({ hasText: longName })).toBeVisible()
    await page.keyboard.press('Escape')
    await long.hover()
    await expect(page.getByRole('tooltip').filter({ hasText: longName })).toBeVisible()
    const before = await search.boundingBox()
    await list.evaluate((el) => {
      el.scrollTop = el.scrollHeight
    })
    expect(await list.evaluate((el) => el.scrollTop)).toBeGreaterThan(0)
    expect((await search.boundingBox())!.y).toBe(before!.y)
    await search.fill('no-match')
    await expect(sidebar.getByText('未找到匹配模型', { exact: true })).toBeVisible()
    await search.fill('')
    await page.screenshot({ path: testInfo.outputPath(`model-picker-${theme}.png`) })
  }
  await page.setViewportSize({ width: 1440, height: 450 })
  const shortList = (await list.boundingBox())!
  expect(shortList.y + shortList.height).toBeLessThanOrEqual(450)
  await list.evaluate((el) => {
    el.scrollTop = el.scrollHeight
  })
  await expect(list.getByRole('button', { name: 'model-23' })).toBeInViewport()
})

test('compact model picker removes redundant summary while retaining keyboard selection', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await openSchedule(page, '?schedule_model=worker')
  const trigger = page.getByTestId('schedule-model-selector')
  await expect(trigger).toHaveAccessibleName('Select a model')
  await expect(trigger).not.toContainText('External model')
  await expect(trigger).not.toContainText('openai-completions')
  await expect(trigger).not.toContainText('2')
  await trigger.press('Enter')
  const picker = page.getByRole('dialog', { name: 'Select a model' })
  const search = picker.getByRole('textbox', { name: 'External model' })
  await search.fill('worker-b')
  await search.press('ArrowDown')
  await expect(picker.getByRole('button', { name: 'worker-b' })).toBeFocused()
  await page.screenshot({
    path: testInfo.outputPath('model-picker-mobile.png'),
    animations: 'disabled',
  })
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
})

for (const width of [1440, 390]) {
  test(`configured share order uses saved data while editing at ${width}px`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 })
    const detail = detailForModel('worker')
    const a = entry('entry-a', 'model-a', 20)
    const b = entry('entry-b', 'model-b', 60)
    const c = entry('entry-c', 'model-c', 20)
    c.runtime.state = 'cooldown'
    c.routable = false
    c.reason_code = 'entry_cooldown'
    const disabled = { ...entry('entry-d', 'model-d', 90), enabled: false, configured_share: 0 }
    a.configured_share = 0.2
    b.configured_share = 0.6
    c.configured_share = 0.2
    a.effective_share = 0.25
    b.effective_share = 0.75
    c.effective_share = 0
    disabled.effective_share = 0
    detail.groups[0]!.entries = [a, b, c, disabled]
    detail.groups[1]!.entries = [
      { ...entry('entry-e', 'model-e', 100), configured_share: 0, effective_share: 0 },
    ]
    await installScheduleRoutes(page, { projectDetail: () => detail })
    let fail = true
    await page.route('**/api/model-route/schedule', async (route) => {
      if (route.request().method() !== 'PATCH') return route.fallback()
      if (fail) return route.fulfill(response({}, 500))
      // The refreshed snapshot, not the submitted 90, is authoritative.
      a.weight = 80
      a.configured_share = 80 / 160
      b.configured_share = 60 / 160
      c.configured_share = 20 / 160
      detail.snapshot_revision = 12
      return route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
    })
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleDetailReady(page)
    const assertOrder = async (expected: string[]) => {
      await expect
        .poll(() =>
          rows(page).evaluateAll((elements) =>
            elements.map((element) => element.getAttribute('data-row-key')),
          ),
        )
        .toEqual(expected)
    }
    const initial = ['1:entry-b', '1:entry-a', '1:entry-c', '1:entry-d', '2:entry-e']
    await assertOrder(initial)
    await expect(rows(page).filter({ hasText: 'model-c' }).getByRole('cell').nth(4)).toContainText(
      '20.0%',
    )
    await expect(rows(page).filter({ hasText: 'model-d' }).getByRole('cell').nth(4)).toContainText(
      '0.0%',
    )
    await expect(rows(page).filter({ hasText: 'model-e' }).getByRole('cell').nth(4)).toContainText(
      '0.0%',
    )
    const weight = rows(page)
      .filter({ hasText: 'model-a' })
      .getByRole('spinbutton', { name: /Weight model-a/ })
    await weight.fill('90')
    await expect(weight).toBeFocused()
    await expect(rows(page).filter({ hasText: 'model-a' }).getByRole('cell').nth(4)).toContainText(
      '52.9%',
    )
    await assertOrder(initial)
    await page.getByRole('button', { name: 'Save', exact: true }).click()
    await expect(page.getByRole('alert').first()).toBeVisible()
    await assertOrder(initial)
    fail = false
    // The 500 response cannot prove whether the write committed; reload before
    // deciding what to do with the preserved draft in this controlled fixture.
    await page.reload()
    await waitForScheduleDetailReady(page)
    await page.getByRole('button', { name: 'Save', exact: true }).click()
    await expect(page).not.toHaveURL(/schedule_draft=/)
    await assertOrder(['1:entry-a', '1:entry-b', '1:entry-c', '1:entry-d', '2:entry-e'])
    await expect(rows(page).filter({ hasText: 'model-a' }).getByRole('cell').nth(4)).toContainText(
      '50.0%',
    )
    await expect(weight).toHaveValue('80')
    await page.screenshot({ path: testInfo.outputPath('share-order.png'), fullPage: true })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  })
}

for (const width of [1440, 390]) {
  test(`priority groups remain stable while editing and follow saved data at ${width}px`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 })
    const detail = detailForModel('worker')
    detail.groups[0]!.entries = [
      entry('entry-1', 'model-a', 50, 3),
      entry('entry-3', 'model-c', 50, 1),
    ]
    detail.groups[1]!.entries = [
      entry('entry-2', 'model-b', 50, 2),
      entry('entry-4', 'model-d', 50, 1),
    ]
    detail.groups[0]!.entries[0]!.effective_share = 0
    for (const candidate of detail.groups[1]!.entries) {
      candidate.configured_share = 0
      candidate.effective_share = 0
    }
    await installScheduleRoutes(page, { projectDetail: () => detail })
    let fail = true
    await page.route('**/api/model-route/schedule', async (route) => {
      if (route.request().method() !== 'PATCH') return route.fallback()
      if (fail) return route.fulfill(response({}, 500))
      detail.groups[0]!.entries[0]!.priority = 1
      detail.groups[0]!.entries[0]!.configured_share = 0.5
      detail.groups[0]!.entries[0]!.effective_share = 0.5
      detail.groups[0]!.entries[1]!.configured_share = 0.5
      detail.groups[0]!.entries[1]!.effective_share = 0.5
      detail.snapshot_revision = 12
      return route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
    })
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleDetailReady(page)
    const sequence = page.locator('[data-priority-group], [data-row-key]')
    const assertSequence = async (expected: string[]) => {
      await expect
        .poll(() =>
          sequence.evaluateAll((elements) =>
            elements.map(
              (element) =>
                element.getAttribute('data-priority-group') ?? element.getAttribute('data-row-key'),
            ),
          ),
        )
        .toEqual(expected)
    }
    const initial = ['1', '1:entry-3', '2:entry-4', '2', '2:entry-2', '3', '1:entry-1']
    await assertSequence(initial)
    await expect(page.locator('[data-priority-group="1"]')).toContainText('Priority 1')
    await page.screenshot({ path: testInfo.outputPath('priority-groups.png'), fullPage: true })
    const input = rows(page)
      .filter({ hasText: 'model-a' })
      .getByRole('spinbutton', { name: /Priority model-a/ })
    await input.fill('1')
    await expect(input).toBeFocused()
    await assertSequence(initial)
    await page.getByRole('button', { name: 'Save', exact: true }).click()
    await expect(page.getByRole('alert').first()).toBeVisible()
    await expect(input).toHaveValue('1')
    await assertSequence(initial)
    await page.reload()
    await waitForScheduleDetailReady(page)
    await assertSequence(initial)
    await expect(
      rows(page)
        .filter({ hasText: 'model-a' })
        .getByRole('spinbutton', { name: /Priority model-a/ }),
    ).toHaveValue('1')
    fail = false
    await page.getByRole('button', { name: 'Save', exact: true }).click()
    await expect(page).not.toHaveURL(/schedule_draft=/)
    await assertSequence(['1', '1:entry-1', '1:entry-3', '2:entry-4', '2', '2:entry-2'])
    await page.reload()
    await waitForScheduleDetailReady(page)
    await assertSequence(['1', '1:entry-1', '1:entry-3', '2:entry-4', '2', '2:entry-2'])
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  })
}

for (const [locale, label] of [
  ['en-US', 'Priority'],
  ['zh-CN', '优先级'],
]) {
  test(`priority group heading is localized in ${locale}`, async ({ page }) => {
    await installScheduleRoutes(page)
    await page.addInitScript((value) => localStorage.setItem('gpt-load.locale', value), locale)
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleTable(page)
    const heading = page.locator('[data-priority-group]').first()
    const headingCell = heading.getByRole('rowheader')
    await expect(headingCell).toHaveText(`${label} 1`)
    await expect(headingCell).toHaveAttribute('colspan', '6')
  })
}

test('schedule detail is a distinct task surface at desktop and mobile sizes', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/schedule-desktop.png`,
      fullPage: true,
    })
  const table = page.getByRole('table', { name: 'Schedule detail' })
  const panel = page.locator('[data-content-panel]').filter({ has: table })
  await expect(panel).toHaveCount(1)
  await expect(panel).toHaveCSS('border-top-width', '1px')
  await expect(panel.locator('[data-testid="schedule-model-list"]')).toHaveCount(0)
  await page.setViewportSize({ width: 390, height: 844 })
  await expect(table).toBeVisible()
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/schedule-mobile.png`,
      fullPage: true,
    })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.evaluate(() => localStorage.setItem('gpt-load.theme', 'dark'))
  await page.reload()
  await waitForScheduleDetailReady(page)
  await expect(panel).toHaveCSS('background-color', 'rgb(23, 27, 32)')
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/schedule-mobile-dark.png`,
      fullPage: true,
    })
})

async function installVersionedSchedule(
  page: Page,
  options: { externalAfterFirst?: boolean; failRefresh?: boolean } = {},
) {
  await installScheduleRoutes(page)
  const state = detailForModel('worker')
  const requests: SchedulePatch[] = []
  let releaseFirst = () => {}
  const firstHeld = new Promise<void>((resolve) => {
    releaseFirst = resolve
  })
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    if (options.failRefresh && requests.length > 0) {
      await route.fulfill(response({}, 500))
      return
    }
    await route.fulfill(response(state))
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    const patch = route.request().postDataJSON() as SchedulePatch
    requests.push(patch)
    if (requests.length === 1) await firstHeld
    if (patch.snapshot_revision !== state.snapshot_revision) {
      await route.fulfill(conflictResponse())
      return
    }
    for (const update of patch.updates) {
      const group = state.groups.find((item) => item.group_id === update.group_id)
      const target = group?.entries.find((item) => item.entry_id === update.entry_id)
      if (target && update.enabled !== undefined) target.enabled = update.enabled
      if (target && update.weight != null) target.weight = update.weight
    }
    state.snapshot_revision++
    if (requests.length === 1 && options.externalAfterFirst) {
      state.groups[0]!.entries[0]!.weight = 73
      state.snapshot_revision++
    }
    await route.fulfill(response({ snapshot_revision_new: state.snapshot_revision, detail: null }))
  })
  return { state, requests, releaseFirst }
}

test('new model accepts its first write while previous model write is pending', async ({
  page,
}) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  const other = detailForModel('worker-b')
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    if (new URL(route.request().url()).searchParams.get('external_model') === 'worker-b')
      return route.fulfill(response(other))
    return route.fallback()
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (
      route.request().method() !== 'PATCH' ||
      route.request().postDataJSON().external_model !== 'worker-b'
    )
      return route.fallback()
    const patch = route.request().postDataJSON() as SchedulePatch
    requests.push(patch)
    other.groups[1]!.entries[0]!.enabled = false
    other.snapshot_revision++
    await route.fulfill(response({ snapshot_revision_new: other.snapshot_revision, detail: null }))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  await rows(page).nth(1).getByRole('switch').click()
  try {
    await expect.poll(() => requests.length).toBe(2)
    expect(requests[1]!.external_model).toBe('worker-b')
    expect(other.groups[1]!.entries[0]!.enabled).toBe(false)
  } finally {
    releaseFirst()
  }
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(false)
  expect(requests.map((request) => request.external_model)).toEqual(['worker', 'worker-b'])
  await expect(page).toHaveURL(/schedule_model=worker-b/)
})

test('single successful switch observes a subsequent external publication', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page, {
    externalAfterFirst: true,
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  releaseFirst()
  await expect.poll(() => state.groups[0]!.entries[0]!.weight).toBe(73)
  await expect(page.locator('#weight-0')).toHaveValue('73')
  expect(requests).toHaveLength(1)
})

test('rapid switches across entries commit both intentions', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await rows(page).nth(1).getByRole('switch').click()
  releaseFirst()
  await expect.poll(() => state.groups[1]!.entries[0]!.enabled).toBe(false)
  expect(state.groups[0]!.entries[0]!.enabled).toBe(false)
  expect(requests.map((request) => request.snapshot_revision)).toEqual([11, 12])
})

test('rapid repeated switch retains the final intention', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const toggle = rows(page).first().getByRole('switch')
  await toggle.click()
  await expect.poll(() => requests.length).toBe(1)
  try {
    await expect(toggle).toBeEnabled()
    await toggle.click()
  } finally {
    releaseFirst()
  }
  await expect.poll(() => requests.length).toBe(2)
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(true)
  await expect(toggle).toBeChecked()
})

test('switch recovers after unrelated configuration changes', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  state.groups[1]!.entries[0]!.weight = 73
  state.snapshot_revision++
  releaseFirst()
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(false)
  expect(state.groups[1]!.entries[0]!.weight).toBe(73)
  expect(requests.map((request) => request.snapshot_revision)).toEqual([11, 12])
  await expect(page.getByText('The configuration changed. Refresh and try again.')).toHaveCount(0)
})

test('recovered first switch does not authorize a replaced second target', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await rows(page).nth(1).getByRole('switch').click()
  state.groups[1]!.entries[0]!.model_id = 'replacement'
  state.snapshot_revision++
  releaseFirst()
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  expect(requests).toHaveLength(2)
  expect(state.groups[1]!.entries[0]!.enabled).toBe(true)
})

test('third click during second write retains latest intent', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  let releaseSecond = () => {}
  const held = new Promise<void>((resolve) => {
    releaseSecond = resolve
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH' || requests.length !== 1) return route.fallback()
    const patch = route.request().postDataJSON() as SchedulePatch
    requests.push(patch)
    await held
    state.groups[0]!.entries[0]!.enabled = patch.updates[0]!.enabled!
    state.snapshot_revision++
    await route.fulfill(response({ snapshot_revision_new: state.snapshot_revision, detail: null }))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const toggle = rows(page).first().getByRole('switch')
  await toggle.click()
  await expect.poll(() => requests.length).toBe(1)
  await toggle.click()
  releaseFirst()
  await expect.poll(() => requests.length).toBe(2)
  await toggle.click()
  releaseSecond()
  await expect.poll(() => requests.length).toBe(3)
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(false)
})

test('late unknown result blocks its model but not the newly selected model', async ({ page }) => {
  const { requests, releaseFirst } = await installVersionedSchedule(page)
  let releaseFailure = () => {}
  const held = new Promise<void>((resolve) => {
    releaseFailure = resolve
  })
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    if (new URL(route.request().url()).searchParams.get('external_model') === 'worker-b')
      return route.fulfill(response(detailForModel('worker-b')))
    return route.fallback()
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    const patch = route.request().postDataJSON() as SchedulePatch
    if (patch.external_model !== 'worker') return route.fallback()
    requests.push(patch)
    await held
    await route.abort('failed')
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  releaseFailure()
  await expect(rows(page).nth(1).getByRole('switch')).toBeEnabled()
  await page.getByRole('button', { name: 'worker', exact: true }).click()
  await expect(rows(page).first().getByRole('switch')).toBeDisabled()
  releaseFirst()
})

test('recovered switch does not authorize an old draft', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-1').fill('37')
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  state.groups[1]!.entries[0]!.weight = 73
  state.snapshot_revision++
  releaseFirst()
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(false)
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  expect(requests).toHaveLength(2)
  expect(state.groups[1]!.entries[0]!.weight).toBe(73)
  await expect(page.locator('#weight-1')).toHaveValue('37')
  await expect(page).toHaveURL(/schedule_draft=/)
})

test('switch does not overwrite a changed target', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  state.groups[0]!.entries[0]!.weight = 73
  state.snapshot_revision++
  releaseFirst()
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  expect(requests).toHaveLength(1)
  expect(state.groups[0]!.entries[0]!.enabled).toBe(true)
})

test('unknown switch result blocks dependent writes', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    requests.push(route.request().postDataJSON() as SchedulePatch)
    await route.abort('failed')
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-1').fill('37')
  await rows(page).first().getByRole('switch').click()
  await expect(
    page
      .getByText(
        'The result is unknown. Confirm the request has finished, reload the page, and verify the configuration before making changes.',
      )
      .first(),
  ).toBeVisible()
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  expect(requests).toHaveLength(1)
  expect(state.groups[1]!.entries[0]!.weight).not.toBe(37)
  await expect(page.locator('#weight-1')).toHaveValue('37')
  await expect(page.getByRole('button', { name: 'Refresh to resolve' })).toHaveCount(0)
  await page.getByRole('button', { name: 'Discard changes', exact: true }).click()
  await expect(
    page
      .getByTestId('schedule-panel')
      .getByRole('alert')
      .filter({ hasText: 'The result is unknown.' }),
  ).toBeVisible()
  await expect(rows(page).first().getByRole('switch')).toBeDisabled()
  releaseFirst()
})

test('unknown switch result stays blocked when old observation precedes a late commit', async ({
  page,
}) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    requests.push(route.request().postDataJSON() as SchedulePatch)
    await route.abort('failed')
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect(
    page
      .getByText(
        'The result is unknown. Confirm the request has finished, reload the page, and verify the configuration before making changes.',
      )
      .first(),
  ).toBeVisible()
  expect(state.groups[0]!.entries[0]!.enabled).toBe(true)
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect(rows(page).first().getByRole('switch')).toBeDisabled()
  state.groups[0]!.entries[0]!.enabled = false
  state.snapshot_revision++
  await page.locator('#weight-1').fill('37')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  expect(requests).toHaveLength(1)
  expect(state.groups[1]!.entries[0]!.weight).not.toBe(37)
  releaseFirst()
})

test('a committed switch with an error response remains unknown', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    requests.push(route.request().postDataJSON() as SchedulePatch)
    state.groups[0]!.entries[0]!.enabled = false
    state.snapshot_revision++
    await route.fulfill(response({}, 500))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect(
    page
      .getByText(
        'The result is unknown. Confirm the request has finished, reload the page, and verify the configuration before making changes.',
      )
      .first(),
  ).toBeVisible()
  expect(state.groups[0]!.entries[0]!.enabled).toBe(false)
  await expect(rows(page).nth(1).getByRole('switch')).toBeDisabled()
  expect(requests).toHaveLength(1)
  releaseFirst()
})

test('successful switch with failed refresh blocks further writes', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page, {
    failRefresh: true,
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  releaseFirst()
  await expect(
    page
      .getByText(
        'The change was saved, but refreshing failed. Refresh before making further changes.',
      )
      .first(),
  ).toBeVisible()
  expect(state.groups[0]!.entries[0]!.enabled).toBe(false)
  await expect(rows(page).nth(1).getByRole('switch')).toBeDisabled()
  expect(requests).toHaveLength(1)
})

test('save following an in-flight switch commits the draft', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-0').fill('37')
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  releaseFirst()
  await expect.poll(() => state.groups[0]!.entries[0]!.weight).toBe(37)
  expect(state.groups[0]!.entries[0]!.enabled).toBe(false)
  expect(requests.map((request) => request.snapshot_revision)).toEqual([11, 12])
})

test('external write after a switch blocks a queued draft save', async ({ page }) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page, {
    externalAfterFirst: true,
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-0').fill('37')
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  releaseFirst()
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  expect(requests).toHaveLength(1)
  expect(state.groups[0]!.entries[0]!.weight).toBe(73)
  await expect(page.locator('#weight-0')).toHaveValue('37')
  await expect(page).toHaveURL(/schedule_draft=/)
})

test('real revision conflict refreshes server values without losing a draft', async ({ page }) => {
  await installScheduleRoutes(page)
  let updated = false
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    const detail = detailForModel('worker')
    if (updated) {
      detail.snapshot_revision = 12
      detail.groups[1]!.entries[0]!.weight = 73
    }
    await route.fulfill(response(detail))
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    updated = true
    await route.fulfill(conflictResponse())
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-0').fill('37')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect(page.locator('#weight-1')).toHaveValue('73')
  await expect(page.locator('#weight-0')).toHaveValue('37')
  await expect(page).toHaveURL(/schedule_draft=/)
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
})

test('switching model while a write is pending does not replay queued changes on the new model', async ({
  page,
}) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page)
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    if (new URL(route.request().url()).searchParams.get('external_model') === 'worker-b') {
      return route.fulfill(response(detailForModel('worker-b')))
    }
    return route.fallback()
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  await rows(page).nth(1).getByRole('switch').click()
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  releaseFirst()
  await expect.poll(() => state.groups[0]!.entries[0]!.enabled).toBe(false)
  await expect(rows(page).first().getByRole('switch')).toBeVisible()
  await expect.poll(() => requests.length).toBe(1)
  expect(requests[0]!.external_model).toBe('worker')
})

test('successful switch with failed refresh reports stale state without retrying the write', async ({
  page,
}) => {
  const { state, requests, releaseFirst } = await installVersionedSchedule(page, {
    failRefresh: true,
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await rows(page).first().getByRole('switch').click()
  await expect.poll(() => requests.length).toBe(1)
  releaseFirst()
  await expect(
    page
      .getByTestId('astryx-shell')
      .getByText(
        'The change was saved, but refreshing failed. Refresh before making further changes.',
      ),
  ).toBeVisible()
  expect(requests).toHaveLength(1)
  expect(state.groups[0]!.entries[0]!.enabled).toBe(false)
})

test('candidate headings and controls have compact centered desktop alignment', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  for (const width of [768, 1200, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    const geometry = await page.evaluate(() => {
      const headers = [...document.querySelectorAll<HTMLElement>('[data-schedule-candidates] th')]
      const row = document.querySelector<HTMLElement>('[data-row-key]')!
      const textBounds = (element: Element) => {
        const range = document.createRange()
        range.selectNodeContents(element)
        return range.getBoundingClientRect()
      }
      const titles = [...headers[3]!.children].map(textBounds)
      const controls = [
        ...row.querySelector<HTMLElement>('[data-schedule-settings]')!.children,
      ].map((element) => element.getBoundingClientRect())
      return {
        identityHeader: textBounds(headers[0]!).left,
        identityContent: row.querySelector('td strong')!.getBoundingClientRect().left,
        gaps: controls.slice(1).map((rect, index) => rect.left - controls[index]!.right),
        centers: titles.map((rect, index) =>
          Math.abs((rect.left + rect.right - controls[index]!.left - controls[index]!.right) / 2),
        ),
      }
    })
    for (const gap of geometry.gaps) {
      expect(gap, `${width}px control gap`).toBeGreaterThanOrEqual(12)
      expect(gap, `${width}px control gap`).toBeLessThanOrEqual(16)
    }
    expect(
      Math.abs(geometry.identityHeader - geometry.identityContent),
      `${width}px identity`,
    ).toBeLessThanOrEqual(1)
    for (const center of geometry.centers)
      expect(center, `${width}px heading center`).toBeLessThanOrEqual(1)
  }
})

test('disabled status has no misleading edge stripe in either theme', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await waitForScheduleTable(page)
    const disabled = rows(page).nth(1)
    await expect(disabled.getByRole('cell').nth(1)).toContainText('disabled')
    await expect(disabled.getByRole('switch')).toBeChecked()
    expect(await disabled.evaluate((element) => getComputedStyle(element).boxShadow), theme).toBe(
      'none',
    )
    await rowSelection(disabled).press('Enter')
    await expect(rowSelection(disabled)).toHaveAttribute('aria-pressed', 'true')
    await expect(rowSelection(disabled)).toBeFocused()
  }
})

test('disabled schedule rows remain visually distinct without changing their switches', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const disabledGroup = rows(page).nth(1)
  await expect(disabledGroup.getByRole('switch')).toBeChecked()
  await expect(disabledGroup.getByRole('cell').nth(1)).toContainText('disabled')
  await disabledGroup.click()
  await page.locator('#weight-1').fill('40')
  await disabledGroup.hover()
  await expect(rowSelection(disabledGroup)).toHaveAttribute('aria-pressed', 'true')
  await expect(disabledGroup.getByRole('switch')).toBeChecked()
  await expect(disabledGroup.getByRole('cell').nth(1)).toContainText('disabled')
  const selectedColors = await disabledGroup.evaluate((element) => {
    const probe = document.createElement('i')
    probe.style.backgroundColor = 'var(--color-action-soft)'
    element.append(probe)
    const actual = getComputedStyle(element).backgroundColor
    const expected = getComputedStyle(probe).backgroundColor
    probe.remove()
    return { actual, expected }
  })
  expect(selectedColors.actual).toBe(selectedColors.expected)
  await page.screenshot({ path: testInfo.outputPath('disabled-selected-draft-light.png') })
  await page.evaluate(() => localStorage.setItem('gpt-load.theme', 'dark'))
  await page.reload()
  await waitForScheduleDetailReady(page)
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(disabledGroup.getByRole('cell').nth(1)).toContainText('disabled')
  await page.screenshot({ path: testInfo.outputPath('disabled-selected-draft-dark.png') })
})

test('schedule header tracks remain aligned and balanced on wide screens', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  for (const width of [1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    const geometry = await page.evaluate(() => {
      const headers = [...document.querySelectorAll<HTMLElement>('[data-schedule-candidates] th')]
      const row = document.querySelector<HTMLElement>('[data-row-key]')!
      const settings = row.querySelector<HTMLElement>('[data-schedule-settings]')!
      const titles = [...headers[3]!.children] as HTMLElement[]
      const controls = [...settings.children] as HTMLElement[]
      const titleBounds = titles.map((title) => {
        const range = document.createRange()
        range.selectNodeContents(title)
        const text = range.getBoundingClientRect()
        const track = title.getBoundingClientRect()
        return { textRight: text.right, trackRight: track.right, left: track.left }
      })
      return {
        identityWidth: headers[0]!.getBoundingClientRect().width,
        statusWidth: headers[1]!.getBoundingClientRect().width,
        metricsWidth: headers[2]!.getBoundingClientRect().width,
        reasoningWidth: titles[2]!.getBoundingClientRect().width,
        titleBounds,
        controlLefts: controls.map((control) => control.getBoundingClientRect().left),
      }
    })
    expect(geometry.identityWidth, `${width}px identity track`).toBeGreaterThanOrEqual(200)
    expect(geometry.identityWidth, `${width}px identity versus status`).toBeGreaterThan(
      geometry.statusWidth,
    )
    expect(geometry.identityWidth, `${width}px identity versus metrics`).toBeGreaterThan(
      geometry.metricsWidth,
    )
    expect(geometry.reasoningWidth, `${width}px reasoning track`).toBeLessThanOrEqual(113)
    for (const [index, title] of geometry.titleBounds.entries()) {
      expect(title.textRight, `${width}px title ${index} fits`).toBeLessThanOrEqual(
        title.trackRight + 1,
      )
      expect(
        Math.abs(title.left - geometry.controlLefts[index]!),
        `${width}px column ${index}`,
      ).toBeLessThanOrEqual(1)
    }
  }
})

test('Chinese schedule headings and ordinary rows fit desktop tracks', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await page.setViewportSize({ width: 1200, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  for (const width of [768, 1199, 1200, 1439, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    const geometry = await page.evaluate(() => {
      const headers = [...document.querySelectorAll<HTMLElement>('[data-schedule-candidates] th')]
      const lineCount = (element: HTMLElement) => {
        const range = document.createRange()
        range.selectNodeContents(element)
        return new Set([...range.getClientRects()].map((rect) => Math.round(rect.top))).size
      }
      const visibleRows = [...document.querySelectorAll<HTMLElement>('[data-row-key]')]
      return {
        lines: [lineCount(headers[1]!), lineCount(headers[4]!)],
        statusLines: visibleRows.map((row) =>
          lineCount(row.querySelectorAll<HTMLElement>('td')[1]!.firstElementChild as HTMLElement),
        ),
        heights: visibleRows.map((row) => row.getBoundingClientRect().height),
        actionRight: headers[5]!.getBoundingClientRect().right,
        buttonRight: Math.max(
          ...[...visibleRows[0]!.querySelectorAll('td:last-child button')]
            .filter((button) => button.getBoundingClientRect().width > 0)
            .map((button) => button.getBoundingClientRect().right),
        ),
        pageWidth: document.documentElement.scrollWidth,
      }
    })
    expect(geometry.lines, `${width}px headings`).toEqual([1, 1])
    expect(geometry.statusLines, `${width}px eligibility`).toEqual([1, 1])
    expect(
      Math.abs(geometry.heights[0]! - geometry.heights[1]!),
      `${width}px rows`,
    ).toBeLessThanOrEqual(1)
    expect(
      Math.abs(geometry.actionRight - geometry.buttonRight),
      `${width}px actions`,
    ).toBeLessThanOrEqual(1)
    expect(geometry.pageWidth).toBeLessThanOrEqual(width)
    if (width === 1440 || width === 1920)
      await page.screenshot({ path: testInfo.outputPath(`schedule-${width}-zh.png`) })
    const wrap = page.getByRole('table').locator('..')
    await wrap.evaluate((element) => {
      element.scrollLeft = element.scrollWidth
    })

    const reachable = await wrap.evaluate((element) => {
      const button = element.querySelector('[data-row-key] td:last-child button')!
      return button.getBoundingClientRect().right <= element.getBoundingClientRect().right + 1
    })
    expect(reachable, `${width}px last column reachable`).toBe(true)
  }
})

test('Chinese tier-demoted eligibility has no orphan character or uneven ordinary row', async ({
  page,
}) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.groups[0]!.entries[0]!.reason_code = 'tier_demoted'
      detail.groups[1]!.enabled = true
      return detail
    },
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  const status = rows(page).first().getByRole('cell').nth(1).locator('span').first()
  await expect(status).toHaveText('可调度')

  for (const width of [768, 1199, 1200, 1439, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    const lineLengths = await status.evaluate((element) => {
      const text = element.firstChild!
      const lines = new Map<number, number>()
      for (let index = 0; index < text.textContent!.length; index++) {
        const range = document.createRange()
        range.setStart(text, index)
        range.setEnd(text, index + 1)
        const top = Math.round(range.getBoundingClientRect().top)
        lines.set(top, (lines.get(top) ?? 0) + 1)
      }
      return [...lines.values()]
    })
    expect(lineLengths.at(-1), `${width}px final status line`).toBeGreaterThan(1)
    const heights = await rows(page).evaluateAll((elements) =>
      elements.map((element) => element.getBoundingClientRect().height),
    )
    expect(
      Math.abs(heights[0]! - heights[1]!),
      `${width}px ordinary row heights`,
    ).toBeLessThanOrEqual(1)
  }
})

test('Chinese schedule switches to usable cards at 767px', async ({ page }, testInfo) => {
  await installScheduleRoutes(page)
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await page.setViewportSize({ width: 767, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  await expect(page.getByRole('columnheader').first()).toBeHidden()
  await expect(rows(page).first().getByRole('switch')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(767)
  await page.screenshot({ path: testInfo.outputPath('schedule-767-zh.png') })
})

test('optimistic disable hides schedulable eligibility and failure restores the saved snapshot', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  let release: () => void = () => {}
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    await gate
    await route.fulfill(response({}, 500))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const row = rows(page).first()
  const status = row.getByRole('cell').nth(1)
  await row.getByRole('switch', { name: /^Disable entry model-a/ }).click()
  try {
    await expect(row.getByRole('switch')).not.toBeChecked()
    await expect(row.getByRole('switch')).toHaveAccessibleName(/^Enable entry model-a/)
    await expect(status).toHaveText('Route entry is disabled')
    await expect(status).not.toContainText('Schedulable')
  } finally {
    release()
  }
  await expect(row.getByRole('switch')).toBeChecked()
  expect(await row.evaluate((element) => getComputedStyle(element).boxShadow)).toBe('none')
  await expect(status).toContainText('Schedulable')
})

test('optimistic enable does not show a stale disabled reason before rollback', async ({
  page,
}) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      const candidate = detail.groups[0]!.entries[0]!
      candidate.enabled = false
      candidate.routable = false
      candidate.reason_code = 'entry_disabled'
      return detail
    },
  })
  let release: () => void = () => {}
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    await gate
    await route.fulfill(response({}, 500))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const row = rows(page).first()
  const status = row.getByRole('cell').nth(1)
  await expect(status).toHaveText('Route entry is disabled')
  await row.getByRole('switch', { name: /^Enable entry model-a/ }).click()
  try {
    await expect(row.getByRole('switch')).toBeChecked()
    await expect(status).toHaveText('Unknown route reason')
    await expect(status).not.toContainText('Schedulable')
  } finally {
    release()
  }
  await expect(row.getByRole('switch')).not.toBeChecked()
  await expect(status).toHaveText('Route entry is disabled')
})

test('draft share excludes disabled groups from both numerator and denominator', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#weight-0').fill('100')
  await expect(rows(page).first().getByRole('cell').nth(4)).toContainText('100.0%')
  await expect(rows(page).nth(1).getByRole('cell').nth(4)).toContainText('0.0%')
})

test('candidate status names disabled entries without hiding abnormal health', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      const group = detail.groups[0]!
      group.entries = [
        entry('entry-1', 'model-a', 50),
        ...[
          { enabled: false, routable: false, reason: 'entry_disabled', state: 'available' },
          // Guard against a stale positive scheduler snapshot while the switch is off.
          { enabled: false, routable: true, reason: null, state: 'available' },
          { enabled: false, routable: false, reason: 'entry_disabled', state: 'cooldown' },
          { enabled: false, routable: false, reason: 'entry_disabled', state: 'blacklisted' },
          { enabled: true, routable: true, reason: 'tier_demoted', state: 'available' },
          { enabled: true, routable: false, reason: 'credential_cooldown', state: 'available' },
          { enabled: true, routable: false, reason: 'entry_cooldown', state: 'cooldown' },
          { enabled: true, routable: false, reason: 'entry_blacklisted', state: 'blacklisted' },
          { enabled: true, routable: false, reason: null, state: 'available' },
        ].map((item, index) => ({
          ...entry(`zcase-${index}`, `model-z${index}`, 10),
          enabled: item.enabled,
          routable: item.routable,
          reason_code: item.reason,
          runtime: { ...entry('x', 'x', 1).runtime, state: item.state },
          configured_share: 0,
          effective_share: 0,
        })),
      ]
      detail.groups[1]!.entries.push({
        ...entry('disabled-unhealthy', 'model-z-disabled', 10),
        enabled: false,
        routable: true,
        reason_code: 'entry_disabled',
        runtime: { ...entry('x', 'x', 1).runtime, state: 'blacklisted', failure_count: 2 },
        configured_share: 0,
        effective_share: 0,
      })
      return detail
    },
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  const status = (index: number) => rows(page).nth(index).getByRole('cell').nth(1)
  await expect(status(0)).toHaveText('可调度')
  for (const index of [1, 2, 3, 4]) {
    await expect(rows(page).nth(index).getByRole('switch')).not.toBeChecked()
    await expect(status(index)).toContainText('路由条目已禁用')
    await expect(status(index)).not.toContainText('可调度')
    await expect(status(index)).not.toContainText('条目健康: 可用')
  }
  await expect(status(3)).toContainText('条目健康: 冷却中')
  await expect(status(4)).toContainText('条目健康: 已拉黑')
  await expect(status(5)).toHaveText('可调度')
  await expect(status(6)).toHaveText('凭据正在冷却')
  await expect(status(7)).toContainText('路由条目正在冷却')
  await expect(status(7)).toContainText('条目健康: 冷却中')
  await expect(status(8)).toContainText('条目健康: 已拉黑')
  await expect(status(9)).toHaveText('未知路由原因')
  const disabledGroupRow = rows(page).filter({ hasText: 'model-z-disabled' })
  const disabledGroupStatus = disabledGroupRow.getByRole('cell').nth(1)
  await expect(disabledGroupRow.getByRole('switch')).not.toBeChecked()
  await expect(disabledGroupStatus).toContainText('分组已停用')
  await expect(disabledGroupStatus).toContainText('条目健康: 已拉黑')
  await expect(disabledGroupStatus).toContainText('2 次失败')
  await expect(disabledGroupStatus).not.toContainText('可调度')
  await expect(rows(page).filter({ hasText: 'model-b' }).getByRole('cell').nth(1)).toHaveText(
    '分组已停用',
  )
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.screenshot({
      path: testInfo.outputPath(`candidate-status-${width}.png`),
      fullPage: true,
    })
  }
})

test('schedule status colors preserve eligibility and health meanings without header underlines', async ({
  page,
}) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      const group = detail.groups[0]!
      group.entries = [
        entry('entry-1', 'model-a', 50),
        ...[
          { reason: 'tier_demoted', routable: true, state: 'available', enabled: true },
          { reason: 'credential_cooldown', routable: false, state: 'available', enabled: true },
          { reason: 'entry_cooldown', routable: false, state: 'cooldown', enabled: true },
          { reason: 'entry_blacklisted', routable: false, state: 'blacklisted', enabled: true },
          { reason: 'entry_disabled', routable: false, state: 'available', enabled: false },
          { reason: 'entry_weight_zero', routable: false, state: 'available', enabled: true },
          { reason: null, routable: false, state: 'available', enabled: true },
        ].map((item, index) => ({
          ...entry(`zcase-${index}`, `model-z${index}`, 10),
          reason_code: item.reason,
          routable: item.routable,
          enabled: item.enabled,
          runtime: { ...entry('x', 'x', 1).runtime, state: item.state },
        })),
      ]
      for (const candidate of group.entries.slice(1)) {
        candidate.configured_share = 0
        candidate.effective_share = 0
      }
      return detail
    },
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  const status = (index: number) => rows(page).nth(index).getByRole('cell').nth(1)
  const expected = [
    ['可调度'],
    ['可调度'],
    ['凭据正在冷却'],
    ['路由条目正在冷却', '条目健康: 冷却中'],
    ['路由条目已拉黑', '条目健康: 已拉黑'],
    ['路由条目已禁用'],
    ['路由条目权重为零'],
    ['未知路由原因'],
    ['分组已停用'],
  ]
  for (const [index, lines] of expected.entries()) {
    await expect(status(index)).toHaveText(lines.join(''))
  }
  const color = async (index: number, span = 0) =>
    status(index)
      .locator('span')
      .nth(span)
      .evaluate((element) => getComputedStyle(element).color)
  const header = page.getByRole('columnheader')
  await expect(header.nth(1)).toHaveText('状态')
  for (const cell of await header.all()) {
    expect(await cell.evaluate((element) => getComputedStyle(element).borderBottomWidth)).toBe(
      '0px',
    )
  }
  expect(
    await header
      .first()
      .locator('..')
      .evaluate((element) => getComputedStyle(element).borderBottomWidth),
  ).toBe('0px')

  // Check every visible status line on selected and ordinary rows, in both themes and
  // layouts. Color supplements the full status text, and must remain legible.
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await waitForScheduleTable(page)
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
    const available = await color(0)
    expect(await color(1), `${theme}: both schedulable states`).toBe(available)
    for (const index of [2, 3, 4, 6, 7, 8]) {
      expect(await color(index), `${theme}: non-schedulable state ${index}`).not.toBe(available)
    }
    expect(await color(3, 1)).not.toBe(available)
    expect(await color(4, 1)).not.toBe(available)
    await expect(status(5)).toHaveText('路由条目已禁用')
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 })
      for (const index of [0, 1, 3, 4, 5, 7, 8]) {
        for (const selected of [false, true]) {
          await rows(page)
            .nth(selected ? index : (index + 1) % 9)
            .click()
          for (let span = 0; span < (await status(index).locator('span').count()); span++) {
            const ratio = await status(index)
              .locator('span')
              .nth(span)
              .evaluate((element) => {
                const rgb = (value: string) =>
                  value
                    .match(/[\d.]+/g)!
                    .slice(0, 3)
                    .map(Number)
                const luminance = (value: string) => {
                  const channels = rgb(value).map((channel) => {
                    const n = channel / 255
                    return n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4
                  })
                  return 0.2126 * channels[0]! + 0.7152 * channels[1]! + 0.0722 * channels[2]!
                }
                const foreground = luminance(getComputedStyle(element).color)
                const ownBackground = getComputedStyle(element).backgroundColor
                const background = luminance(
                  ownBackground === 'rgba(0, 0, 0, 0)'
                    ? getComputedStyle(element.closest('[data-row-key]')!).backgroundColor
                    : ownBackground,
                )
                return (
                  (Math.max(foreground, background) + 0.05) /
                  (Math.min(foreground, background) + 0.05)
                )
              })
            expect(
              ratio,
              `${theme} ${width}px row ${index} selected=${selected} line ${span}`,
            ).toBeGreaterThanOrEqual(4.5)
          }
        }
      }
    }
  }
})

test('candidate soft badges and disabled content retain contrast and usable controls', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.groups[0]!.entries.push({
        ...entry('disabled', 'model-disabled', 10),
        enabled: false,
        routable: false,
        reason_code: 'entry_disabled',
        configured_share: 0,
        effective_share: 0,
      })
      return detail
    },
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleTable(page)
  for (const theme of ['light', 'dark']) {
    await page.evaluate((value) => localStorage.setItem('gpt-load.theme', value), theme)
    await page.reload()
    await waitForScheduleTable(page)
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 })
      const active = rows(page).filter({ hasText: 'model-a' })
      const disabled = rows(page).filter({ hasText: 'model-disabled' })
      const disabledGroup = rows(page).filter({ hasText: 'model-b' })
      for (const [row, label] of [
        [active, '可调度'],
        [disabled, '路由条目已禁用'],
        [disabledGroup, '分组已停用'],
      ] as const) {
        const badge = row.getByRole('cell').nth(1).locator('span').first()
        await expect(badge).toHaveText(label)
        const appearance = await badge.evaluate((element) => ({
          background: getComputedStyle(element).backgroundColor,
          dot: getComputedStyle(element, '::before').content,
        }))
        expect(appearance.background, `${theme} ${width} ${label} badge background`).not.toBe(
          'rgba(0, 0, 0, 0)',
        )
        expect(appearance.dot, `${theme} ${width} ${label} dot`).not.toBe('none')
      }
      const textColor = (row: typeof active, selector: string) =>
        row
          .locator(selector)
          .first()
          .evaluate((el) => getComputedStyle(el).color)
      expect(await textColor(disabled, 'strong')).not.toBe(await textColor(active, 'strong'))
      expect(await textColor(disabledGroup, 'strong')).not.toBe(await textColor(active, 'strong'))
      expect(await disabled.evaluate((el) => getComputedStyle(el).opacity)).toBe('1')
      const toggle = disabled.getByRole('switch')
      await expect(toggle).toBeEnabled()
      await expect(toggle).not.toBeChecked()
      await rowSelection(disabled).press('Enter')
      await expect(rowSelection(disabled)).toHaveAttribute('aria-pressed', 'true')
      for (const row of [disabled, disabledGroup]) {
        const contrast = await row.evaluate((element) => {
          const cells = element.querySelectorAll('td')
          const name = cells[0]!.querySelector('strong')!
          const share = cells[4]!
          const track = element.querySelector('[role="switch"]')!.nextElementSibling!
          const thumb = track.firstElementChild!
          const luminance = (color: string) => {
            const channels = color
              .match(/[\d.]+/g)!
              .slice(0, 3)
              .map((value) => {
                const n = Number(value) / 255
                return n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4
              })
            return 0.2126 * channels[0]! + 0.7152 * channels[1]! + 0.0722 * channels[2]!
          }
          const ratio = (a: string, b: string) => {
            const x = luminance(a),
              y = luminance(b)
            return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)
          }
          const bg = getComputedStyle(element).backgroundColor
          const trackBg = getComputedStyle(track).backgroundColor
          return {
            name: ratio(getComputedStyle(name).color, bg),
            share: ratio(getComputedStyle(share).color, bg),
            track: ratio(trackBg, bg),
            thumb: ratio(getComputedStyle(thumb).backgroundColor, trackBg),
          }
        })
        expect(contrast.name, `${theme} ${width} muted name`).toBeGreaterThanOrEqual(4.5)
        expect(contrast.share, `${theme} ${width} muted share`).toBeGreaterThanOrEqual(4.5)
        expect(contrast.track, `${theme} ${width} switch track`).toBeGreaterThanOrEqual(3)
        expect(contrast.thumb, `${theme} ${width} switch thumb`).toBeGreaterThanOrEqual(3)
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      )
      await page.screenshot({
        path: testInfo.outputPath(`soft-badges-${theme}-${width}.png`),
        fullPage: true,
      })
    }
  }
})

test('eligibility snapshot separates health, group statistics and unsaved share preview', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      const group = detail.groups[0]!
      group.request_count = 0
      group.success_rate = 0
      group.entries = [
        entry('entry-1', 'model-a', 50),
        ...[
          [true, 'tier_demoted', 'available'],
          [false, 'credential_cooldown', 'available'],
          [false, 'entry_cooldown', 'cooldown'],
          [false, null, 'blacklisted'],
          [false, 'entry_disabled', 'available'],
        ].map(([routable, reason, health], index) => {
          const candidate = entry(`zcase-${index}`, `model-z${index}`, 10)
          candidate.routable = routable === true
          candidate.reason_code = typeof reason === 'string' ? reason : null
          candidate.runtime.state = String(health)
          candidate.enabled = reason !== 'entry_disabled'
          return candidate
        }),
      ]
      detail.groups[1]!.success_rate = 0
      for (const candidate of group.entries) {
        candidate.configured_share = 0
        candidate.effective_share = 0
      }
      // The one enabled group in this tier owns the whole configured share, and
      // the only routable row carries the whole effective share.
      group.entries[0]!.configured_share = 1
      group.entries[0]!.effective_share = 1
      return detail
    },
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const status = (index: number) => rows(page).nth(index).getByRole('cell').nth(1)
  await expect(status(0)).toContainText('Schedulable')
  await expect(status(0)).not.toContainText('Entry health: Available')
  await expect(status(1)).toHaveText('Schedulable')
  await expect(status(2)).toContainText('Credential is cooling down')
  await expect(status(3)).toContainText('Route entry is cooling down')
  await expect(status(4)).toContainText('Unknown route reason')
  await expect(status(4)).toContainText('Entry health: Blacklisted')
  await expect(status(5)).toHaveText('Route entry is disabled')
  await expect(status(6)).toContainText('Group is disabled')
  await expect(rows(page).first().getByRole('cell').nth(2)).toContainText('—')
  await expect(rows(page).nth(6).getByRole('cell').nth(2)).toContainText('0.0%')
  // A disabled group holds no configured share even before any draft exists.
  await expect(rows(page).first().getByRole('cell').nth(4)).toContainText('100.0%')
  await expect(rows(page).nth(6).getByRole('cell').nth(4)).toContainText('0.0%')
  await page.locator('#weight-0').fill('100')
  await expect(status(1)).toHaveText('Schedulable')
  await expect(rows(page).first().getByRole('cell').nth(4)).toContainText('71.4%')
  await expect(rows(page).nth(6).getByRole('cell').nth(4)).toContainText('0.0%')
  await expect(page.getByText('Unsaved share preview', { exact: true })).toHaveCount(0)
  await expect(page.getByText('Candidates: 1 · Changes: 1', { exact: true })).toBeVisible()
  const toggle = rows(page)
    .first()
    .getByRole('switch', { name: /^Disable entry model-a/ })
  await expect(toggle).toHaveAccessibleName('Disable entry model-a · primary group')
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.screenshot({ path: testInfo.outputPath(`eligibility-${width}.png`), fullPage: true })
  }
})

async function changeReasoning(page: Page, value = 'high') {
  const selector = page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ })
  await selector.click()
  await page.getByRole('option', { name: value, exact: true }).click()
  await expect(selector).toContainText(value)
  return selector
}

const moreButton = (page: Page) =>
  page.getByRole('button', { name: 'More model-a · primary group', exact: true })

const modelSwitchDialog = (page: Page) => page.getByRole('dialog', { name: /Save changes before/ })

test('reasoning-only draft writes URL, survives reload and saves its exact update', async ({
  page,
}) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  await page.reload()
  await waitForScheduleDetailReady(page)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]!.updates).toEqual([
    { group_id: 1, entry_id: 'entry-1', reasoning_effort: 'high' },
  ])
  await expect(page).not.toHaveURL(/schedule_draft=/)
})

test('reasoning-only model switch can cancel then explicitly discard', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await expect(guard).not.toBeVisible()
  await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await guard.getByRole('button', { name: 'Discard and continue', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  await expect(page).not.toHaveURL(/schedule_draft=/)
  await page.getByRole('button', { name: 'worker', exact: true }).click()
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).not.toContainText('high')
})

test('reasoning and numeric drafts survive row toggle with an increased server revision', async ({
  page,
}) => {
  const state: ScheduleRoutes = await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.snapshot_revision =
        11 +
        state.patches.filter((patch) =>
          patch.updates.some((update) => update.enabled !== undefined),
        ).length
      if (detail.snapshot_revision > 11) detail.groups[0]!.entries[0]!.enabled = false
      return detail
    },
  })
  const { patches } = state
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#priority-0').fill('3')
  await page.locator('#weight-0').fill('37')
  await moreButton(page).click()
  await page.getByRole('spinbutton', { name: /Concurrency limit/ }).fill('4')
  await page.keyboard.press('Escape')
  await changeReasoning(page)
  const refreshed = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname === '/api/model-route/schedule/detail' &&
      response.request().method() === 'GET',
  )
  await page
    .getByRole('switch', { name: /^(?:Enable|Disable) entry model-a(?: · primary group)?$/ })
    .click()
  expect((await (await refreshed).json()).data.snapshot_revision).toBe(12)
  await expect.poll(() => patches.length).toBe(1)
  await expect(
    page.getByRole('switch', { name: /^(?:Enable|Disable) entry model-a(?: · primary group)?$/ }),
  ).not.toBeChecked()
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  await expect(page.locator('#priority-0')).toHaveValue('3')
  await expect(page.locator('#weight-0')).toHaveValue('37')
  await moreButton(page).click()
  await expect(page.getByRole('spinbutton', { name: /Concurrency limit/ })).toHaveValue('4')
  await page.keyboard.press('Escape')
  expect(patches[0]!.updates).toEqual([{ group_id: 1, entry_id: 'entry-1', enabled: false }])
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => patches.length).toBe(2)
  expect(patches[1]!.snapshot_revision).toBe(12)
  expect(patches[1]!.updates).toEqual([
    {
      group_id: 1,
      entry_id: 'entry-1',
      priority: 3,
      weight: 37,
      concurrency_limit: 4,
      reasoning_effort: 'high',
    },
  ])
})

test('reasoning-only 409 conflict preserves URL draft and editable selection', async ({ page }) => {
  await installScheduleRoutes(page, { patchOutcome: 'conflict' })

  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
  await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeEnabled()
})

test('reasoning model switch saves the old model before continuing to the requested model', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  let started!: (patch: SchedulePatch) => void
  const requested = new Promise<SchedulePatch>((resolve) => {
    started = resolve
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    started(route.request().postDataJSON() as SchedulePatch)
    await gate
    await route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await modelSwitchDialog(page)
    .getByRole('button', { name: 'Save and continue', exact: true })
    .click()
  try {
    const patch = await requested
    expect(patch.external_model).toBe('worker')
    expect(patch.updates).toEqual([{ group_id: 1, entry_id: 'entry-1', reasoning_effort: 'high' }])
    // The response is held: navigating before successful persistence would lose the draft.
    await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
    await expect(page).toHaveURL(/schedule_draft=/)
  } finally {
    release()
  }
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  await expect(page).not.toHaveURL(/schedule_draft=/)
  await expect(page.getByRole('combobox', { name: /Reasoning policy model-a-b/ })).toBeVisible()
})

for (const outcome of ['error', 'conflict'] as const) {
  test(`reasoning Save and continue ${outcome} stays on the original model with its draft`, async ({
    page,
  }) => {
    const { patches } = await installScheduleRoutes(page, { patchOutcome: outcome })
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleDetailReady(page)
    await changeReasoning(page)
    await expect(page).toHaveURL(/schedule_draft=/)
    const draft = new URL(page.url()).searchParams.get('schedule_draft')
    await page.getByRole('button', { name: 'worker-b', exact: true }).click()
    const guard = modelSwitchDialog(page)
    await guard.getByRole('button', { name: 'Save and continue', exact: true }).click()
    await expect.poll(() => patches.length).toBe(1)
    await expect(
      page
        .getByText(
          outcome === 'conflict'
            ? 'The configuration changed. Refresh and try again.'
            : 'The result is unknown. Confirm the request has finished, reload the page, and verify the configuration before making changes.',
        )
        .first(),
    ).toBeVisible()
    await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
    expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
    await expect(guard).toBeVisible()
    await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
    await expect(
      page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
    ).toContainText('high')
    await changeReasoning(page, 'low')
  })
}

test('reasoning page exit Save and continue waits for successful persistence before leaving', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  let started!: (patch: SchedulePatch) => void
  const requested = new Promise<SchedulePatch>((resolve) => {
    started = resolve
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() !== 'PATCH') return route.fallback()
    started(route.request().postDataJSON() as SchedulePatch)
    await gate
    await route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  const originalURL = page.url()
  await page.getByRole('link', { name: 'Request logs', exact: true }).click()
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await guard.getByRole('button', { name: 'Save and continue', exact: true }).click()
  try {
    expect((await requested).updates).toEqual([
      { group_id: 1, entry_id: 'entry-1', reasoning_effort: 'high' },
    ])
    await expect(page).toHaveURL(originalURL)
    await expect(guard).toBeVisible()
  } finally {
    release()
  }
  await expect(page).toHaveURL(/\/logs/)
  await expect(guard).not.toBeVisible()
})

for (const outcome of ['error', 'conflict'] as const) {
  test(`reasoning page exit Save and continue ${outcome} keeps pending guard and original draft URL`, async ({
    page,
  }) => {
    const { patches } = await installScheduleRoutes(page, { patchOutcome: outcome })
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleDetailReady(page)
    await changeReasoning(page)
    await expect(page).toHaveURL(/schedule_draft=/)
    const originalURL = page.url()
    await page.getByRole('link', { name: 'Request logs', exact: true }).click()
    const guard = modelSwitchDialog(page)
    await guard.getByRole('button', { name: 'Save and continue', exact: true }).click()
    await expect.poll(() => patches.length).toBe(1)
    await expect(
      page
        .getByText(
          outcome === 'conflict'
            ? 'The configuration changed. Refresh and try again.'
            : 'The result is unknown. Confirm the request has finished, reload the page, and verify the configuration before making changes.',
        )
        .first(),
    ).toBeVisible()
    await expect(guard).toBeVisible()
    await expect(page).toHaveURL(originalURL)
    await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
    await expect(
      page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
    ).toContainText('high')
  })
}

test('reasoning browser Back uses the same three-option guard and can stay or discard', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker-b')
  await waitForScheduleDetailReady(page)
  await page.getByRole('button', { name: 'worker', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
  await changeReasoning(page)
  const originalURL = page.url()
  // History traversal is asynchronous; avoid awaiting a navigation that is intentionally blocked.
  await page.evaluate(() => window.history.back())
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await expect(guard.getByRole('button', { name: 'Save and continue', exact: true })).toBeVisible()
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await expect(page).toHaveURL(originalURL)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  await page.evaluate(() => window.history.back())
  await expect(guard).toBeVisible()
  await guard.getByRole('button', { name: 'Discard and continue', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  await expect(page).not.toHaveURL(/schedule_draft=/)
})

test('reasoning draft survives explicit refresh with a newer snapshot revision', async ({
  page,
}) => {
  let revision = 11
  const { patches } = await installScheduleRoutes(page, {
    projectDetail: (model) => ({ ...detailForModel(model), snapshot_revision: revision }),
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  revision = 12
  const refreshed = page.waitForResponse(
    (response) => new URL(response.url()).pathname === '/api/model-route/schedule/detail',
  )
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  expect((await (await refreshed).json()).data.snapshot_revision).toBe(12)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]!.snapshot_revision).toBe(12)
  expect(patches[0]!.updates).toEqual([
    { group_id: 1, entry_id: 'entry-1', reasoning_effort: 'high' },
  ])
})

test('reasoning-only page exit is guarded and beforeunload protects only dirty state', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const unloadPrevented = () =>
    page.evaluate(() => {
      const event = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(event)
      return event.defaultPrevented
    })
  expect(await unloadPrevented()).toBe(false)
  await changeReasoning(page)
  expect(await unloadPrevented()).toBe(true)
  await page.getByRole('link', { name: 'Request logs', exact: true }).click()
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await expect(page).toHaveURL(/\/schedule\?/)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  await page.getByRole('link', { name: 'Request logs', exact: true }).click()
  await guard.getByRole('button', { name: 'Discard and continue', exact: true }).click()
  await expect(page).toHaveURL(/\/logs/)
  expect(await unloadPrevented()).toBe(false)
})

test('row More popover exposes price and concurrency, Escape restores trigger focus', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await expect(page.getByRole('button', { name: 'Price', exact: true })).not.toBeVisible()
  await expect(page.getByRole('spinbutton', { name: /Concurrency limit/ })).not.toBeVisible()
  const trigger = moreButton(page)
  await trigger.focus()
  await trigger.press('Enter')
  const popover = page.getByRole('dialog').filter({
    has: page.locator('#concurrency-0'),
  })
  await expect(popover).toBeVisible()
  await expect(page.getByRole('button', { name: 'Price', exact: true })).toBeVisible()
  const concurrency = popover.locator('#concurrency-0')
  await expect(concurrency).toBeVisible()
  await concurrency.focus()
  await page.keyboard.press('Escape')
  await expect(popover).not.toBeVisible()
  await expect(concurrency).not.toBeVisible()
  await expect(trigger).toBeFocused()
})

test('blacklisted row keeps recovery directly available outside More', async ({ page }) => {
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.groups[0]!.entries[0]!.runtime.state = 'blacklisted'
      return detail
    },
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const recovery = rows(page).first().getByRole('button', { name: 'Recover', exact: true })
  await expect(recovery).toBeVisible()
  const recovered = page.waitForRequest(
    (request) =>
      new URL(request.url()).pathname === '/api/model-route/schedule/recover' &&
      request.method() === 'POST',
  )
  await recovery.click()
  expect((await recovered).postDataJSON()).toEqual({
    group_id: 1,
    entry_id: 'entry-1',
    failure_version: 0,
  })
})

test('sticky schedule header has opaque background over scrolled rows', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const table = page.getByRole('table', { name: 'Schedule detail' })
  const header = table.getByRole('row').first()
  const wrap = page.locator('[data-app-table][data-schedule-candidates]').locator('xpath=..')
  await wrap.evaluate((element) => {
    element.style.height = '90px'
    element.style.maxHeight = '90px'
  })
  expect(await wrap.evaluate((element) => element.scrollHeight > element.clientHeight)).toBe(true)
  await wrap.evaluate((element) => {
    const header = element.querySelector('thead tr')!.getBoundingClientRect()
    const row = element.querySelector('[data-row-key]')!.getBoundingClientRect()
    element.scrollTop += row.top + row.height / 2 - (header.top + header.height / 2)
  })
  await expect.poll(() => wrap.evaluate((element) => element.scrollTop)).toBeGreaterThan(0)
  const coverage = await header.evaluate((element) => {
    const css = getComputedStyle(element)
    const rect = element.getBoundingClientRect()
    const tableElement = element.closest('table')!
    const wrapper = tableElement.parentElement!
    const top = wrapper.getBoundingClientRect().top + wrapper.clientTop
    const probe = document.createElement('span')
    probe.style.backgroundColor = 'var(--color-surface-sunken)'
    element.append(probe)
    const expectedBackground = getComputedStyle(probe).backgroundColor
    probe.remove()
    const x = rect.left + 110
    const y = rect.top + rect.height / 2
    const underlyingRow = Array.from(tableElement.querySelectorAll('[data-row-key]')).some(
      (row) => {
        const bounds = row.getBoundingClientRect()
        return bounds.top < y && bounds.bottom > y
      },
    )
    return {
      position: css.position,
      background: css.backgroundColor,
      expectedBackground,
      pinned: Math.abs(rect.top - top) < 1,
      headerOnTop: element.contains(document.elementFromPoint(x, y)),
      underlyingRow,
    }
  })
  await testInfo.attach('sticky-header-coverage', {
    body: JSON.stringify(coverage, null, 2),
    contentType: 'application/json',
  })
  expect(coverage.position).toBe('sticky')
  expect(coverage.pinned).toBe(true)
  expect(coverage.underlyingRow).toBe(true)
  expect(coverage.headerOnTop).toBe(true)
  expect(coverage.background).toBe(coverage.expectedBackground)
  expect(coverage.background).toMatch(/^rgb\(/)
  await page.screenshot({
    path: testInfo.outputPath('schedule-sticky-scrolled.png'),
    fullPage: true,
  })
})

test('schedule rows support keyboard selection without hijacking input keys', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const first = rows(page).first()
  const second = rows(page).nth(1)
  const firstSelect = first.getByRole('button', { name: 'model-a · primary group', exact: true })
  const secondSelect = second.getByRole('button', {
    name: 'model-b · secondary group',
    exact: true,
  })
  await expect(first).not.toHaveAttribute('aria-selected')
  await expect(first).not.toHaveAttribute('tabindex')
  await firstSelect.press('Enter')
  await expect(firstSelect).toHaveAttribute('aria-pressed', 'true')
  await secondSelect.press('Space')
  await expect(secondSelect).toHaveAttribute('aria-pressed', 'true')
  await expect(firstSelect).toHaveAttribute('aria-pressed', 'false')
  await expect(secondSelect).toBeFocused()
  await expect(page).toHaveURL(/schedule_row=2%3Aentry-2/)
  await first.getByRole('spinbutton').first().press('Enter')
  await expect(secondSelect).toHaveAttribute('aria-pressed', 'true')
})

test('invalid schedule numbers explain their accepted range', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const priority = rows(page).first().getByRole('spinbutton', { name: 'Priority model-a' })
  await priority.fill('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  await expect(priority).toHaveAccessibleDescription(/1/)
  await expect(page.getByText(/Enter a valid value/).first()).toBeVisible()
  await priority.fill('2')
  await expect(priority).not.toHaveAttribute('aria-describedby')
  const weight = rows(page).first().getByRole('spinbutton', { name: 'Weight model-a' })
  await weight.fill('101')
  await expect(weight).toHaveAccessibleDescription(/0.*100/)
})

test('schedule numbers keep incomplete raw drafts editable and unsubmitted', async ({ page }) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)

  const priority = rows(page).first().getByRole('spinbutton', { name: 'Priority model-a' })
  const weight = rows(page).first().getByRole('spinbutton', { name: 'Weight model-a' })
  await expect(priority).toHaveAttribute('type', 'number')
  await expect(priority).toHaveAttribute('min', '1')
  await expect(priority).not.toHaveAttribute('max')
  await expect(priority).toBeEnabled()
  await expect(weight).toHaveAttribute('type', 'number')
  await expect(weight).toHaveAttribute('min', '0')
  await expect(weight).toHaveAttribute('max', '100')
  await moreButton(page).click()
  const concurrency = page.locator('#concurrency-0')
  await expect(concurrency).toHaveAttribute('type', 'text')
  await expect(concurrency).toHaveAttribute('role', 'spinbutton')
  await expect(concurrency).toHaveAttribute('inputmode', 'numeric')
  await expect(concurrency).toHaveAttribute('aria-valuemin', '0')
  await expect(concurrency).toHaveAttribute('aria-valuemax', '2147483647')
  await expect(concurrency).toBeEnabled()
  for (const draft of ['', '-', '-1', '1.5', '2147483648']) {
    await concurrency.fill(draft)
    await expect(concurrency).toHaveValue(draft)
    await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled()
  }
  await concurrency.blur()
  await expect(concurrency).toHaveValue('2147483648')
  expect(patches).toHaveLength(0)
  await page.keyboard.press('Escape')
  await page.goto('/', { waitUntil: 'commit' })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await expect(
    rows(page).first().getByRole('spinbutton', { name: 'Priority model-a' }),
  ).toHaveValue('1')
  expect(patches).toHaveLength(0)
})

test('derived schedule entries disable compact and concurrency inputs', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker-b')
  await waitForScheduleDetailReady(page)
  await expect(page.locator('#priority-0')).toBeDisabled()
  await expect(page.locator('#weight-0')).toBeDisabled()
  await rows(page)
    .first()
    .getByRole('button', { name: /More model-a-b/ })
    .click()
  await expect(page.locator('#concurrency-0')).toBeDisabled()
})

test('concurrency arrow keys step a valid draft without submitting', async ({ page }) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  const input = page.locator('#concurrency-0')
  await input.fill('3')
  await input.press('ArrowUp')
  await expect(input).toHaveValue('4')
  await input.press('ArrowDown')
  await expect(input).toHaveValue('3')
  expect(patches).toHaveLength(0)
  for (const value of ['-', '1.5', '2147483648']) {
    await input.fill(value)
    await input.press('ArrowUp')
    await expect(input).toHaveValue(value)
    await input.press('ArrowDown')
    await expect(input).toHaveValue(value)
  }
  await input.fill('2147483647')
  await input.press('ArrowUp')
  await expect(input).toHaveValue('2147483647')
  await input.fill('0')
  await input.press('ArrowDown')
  await expect(input).toHaveValue('0')
  expect(patches).toHaveLength(0)
})

test('compact desktop uses six semantic columns and 58–84px rows at every desktop breakpoint', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const table = page.getByRole('table', { name: 'Schedule detail' })
  for (const width of [768, 900, 1200, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    await expect(table.getByRole('columnheader')).toHaveCount(6)
    const row = rows(page).first()
    await expect(row.getByRole('cell')).toHaveCount(6)
    const identity = row.getByRole('cell').nth(0)
    await expect(identity.getByText('model-a', { exact: true })).toBeVisible()
    await expect(identity.getByRole('link', { name: 'primary group', exact: true })).toBeVisible()
    await expect(row.getByRole('cell').nth(1)).toHaveText('Schedulable')
    await expect(row.getByRole('cell').nth(2)).toContainText('10')
    await expect(row.getByRole('cell').nth(2)).toContainText('100')
    const settings = row.getByRole('cell').nth(3)
    await expect(
      settings.getByRole('spinbutton', { name: /^Priority model-a(?: · |$)/ }),
    ).toBeVisible()
    await expect(
      settings.getByRole('spinbutton', { name: /^Weight model-a(?: · |$)/ }),
    ).toBeVisible()
    await expect(
      settings.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
    ).toBeVisible()
    // Configured share is normalized within each priority across every row the
    // server includes: the enabled group owns the whole tier, the disabled
    // group contributes and receives nothing (internal/control/route_inspect.go
    // `configuredEntryShares`).
    await expect(row.getByRole('cell').nth(4)).toContainText('100.0%')
    await expect(rows(page).nth(1).getByRole('cell').nth(4)).toContainText('0.0%')
    const settingsGeometry = await row.evaluate((element) => {
      const cells = [...element.querySelectorAll<HTMLElement>('td')]
      const settingsCell = cells[3]!
      const shareCell = cells[4]!
      const combo = settingsCell.querySelector<HTMLElement>('[role="combobox"]')!
      return {
        scroll: settingsCell.scrollWidth,
        client: settingsCell.clientWidth,
        comboRight: combo.getBoundingClientRect().right,
        shareLeft: shareCell.getBoundingClientRect().left,
      }
    })
    expect(
      settingsGeometry.scroll,
      `settings controls stay inside their column at ${width}px`,
    ).toBeLessThanOrEqual(settingsGeometry.client + 1)
    expect(
      settingsGeometry.comboRight,
      `reasoning selector does not reach the share column at ${width}px`,
    ).toBeLessThanOrEqual(settingsGeometry.shareLeft)
    // The share cell must render `100.0%` (the widest real value) inside its own
    // track instead of sliding under the action switch.
    const shareGeometry = await row.evaluate((element) => {
      const cells = [...element.querySelectorAll<HTMLElement>('td')]
      const shareCell = cells[4]!
      const actionsCell = cells[5]!
      const value = document.createRange()
      value.selectNode(shareCell.lastChild!)
      return {
        scroll: shareCell.scrollWidth,
        client: shareCell.clientWidth,
        valueRight: value.getBoundingClientRect().right,
        actionsLeft: actionsCell.getBoundingClientRect().left,
      }
    })
    expect(
      shareGeometry.scroll,
      `share text stays inside its column at ${width}px`,
    ).toBeLessThanOrEqual(shareGeometry.client + 1)
    expect(
      shareGeometry.valueRight,
      `share value does not reach the actions column at ${width}px`,
    ).toBeLessThanOrEqual(shareGeometry.actionsLeft)
    // The actions cell is right-aligned, so any content wider than its track
    // spills leftwards over the share value instead of growing rightwards.
    const actionsGeometry = await row.evaluate((element) => {
      const cells = [...element.querySelectorAll<HTMLElement>('td')]
      const actionsCell = cells[5]!
      const children = [...actionsCell.children].filter(
        (child) => child.getBoundingClientRect().width > 0,
      )
      const content = children.reduce(
        (total, child) =>
          total +
          child.getBoundingClientRect().width +
          Number.parseFloat(getComputedStyle(actionsCell).columnGap || '0'),
        0,
      )
      return {
        scroll: actionsCell.scrollWidth,
        client: actionsCell.clientWidth,
        content,
        firstChildLeft: children[0]!.getBoundingClientRect().left,
        shareRight: cells[4]!.getBoundingClientRect().right,
      }
    })
    expect(
      actionsGeometry.scroll,
      `action controls stay inside their column at ${width}px`,
    ).toBeLessThanOrEqual(actionsGeometry.client + 1)
    expect(
      actionsGeometry.firstChildLeft,
      `action controls do not reach back into the share column at ${width}px`,
    ).toBeGreaterThanOrEqual(actionsGeometry.shareRight)
    await expect(row.getByRole('cell').nth(5).getByRole('switch')).toBeVisible()
    await expect(
      row
        .getByRole('cell')
        .nth(5)
        .getByRole('button', { name: /More|更多/i }),
    ).toBeVisible()
    const geometry = await row.evaluate((element) => {
      const bounds = element.getBoundingClientRect()
      return {
        height: bounds.height,
        columns: getComputedStyle(element).gridTemplateColumns.split(' ').length,
      }
    })
    expect(geometry.height, `58–84px compact row at ${width}px`).toBeGreaterThanOrEqual(58)
    expect(geometry.height).toBeLessThanOrEqual(84)
    expect(geometry.columns).toBe(6)
    expect(await table.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await expect(row.locator('summary')).toHaveCount(0)
    await expect(row.getByRole('progressbar')).toHaveCount(0)
    await expect(page.getByRole('spinbutton', { name: /Concurrency limit/ })).not.toBeVisible()
    await expect(page.getByRole('button', { name: 'Price', exact: true })).not.toBeVisible()
  }
})

test('schedule visible typography keeps metadata and controls readable', async ({ page }) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 390, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const row = rows(page).first()
  const identity = row.getByText('model-a', { exact: true })
  const group = row.getByRole('link', { name: 'primary group', exact: true })
  const readFont = (element: Element) => Number.parseFloat(getComputedStyle(element).fontSize)
  expect(await identity.evaluate(readFont)).toBeGreaterThanOrEqual(13)
  expect(await group.evaluate(readFont)).toBeGreaterThanOrEqual(12)
  expect(
    await row.getByRole('spinbutton', { name: /^Priority model-a(?: · |$)/ }).evaluate(readFont),
  ).toBeGreaterThanOrEqual(14)
})

async function delayPriceLookup(page: Page) {
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  let started!: () => void
  const requested = new Promise<void>((resolve) => {
    started = resolve
  })
  const group = {
    id: 1,
    name: 'prod',
    channel_id: 'openai',
    params: {},
    enabled: true,
    client_protocols: ['openai-completions'],
  }
  await page.route('**/api/models?**', async (route) => {
    started()
    await gate
    await route.fulfill(
      response({
        summary: {
          client_model_count: 1,
          upstream_model_count: 1,
          price_count: 1,
          pending_price_count: 0,
          unreferenced_price_count: 0,
        },
        catalog: { available: false, checked_at_ms: 0, successful_fetch_at_ms: 0, error_code: '' },
        pagination: { page: 1, page_size: 10, total_items: 1, total_pages: 1 },
        items: [
          {
            client_model: 'worker',
            protocols: ['openai-completions'],
            upstream_models: [
              {
                model_id: 'model-a',
                alias_applied: true,
                route_groups: [group],
                affected_groups: [group],
                catalog_reference: null,
                price: {
                  id: 7,
                  channel_id: 'openai',
                  channel_name: 'Channel',
                  channel_mark: 'C',
                  channel_icon: 'openai',
                  model_id: 'model-a',
                  prices: { input: '2', output: '10', cache_read: null, cache_write: null },
                  mode_schedules: {},
                  pricing_status: 'configured',
                  method: 'user_set',
                  matched_provider_id: null,
                  match_source: null,
                  referenced: true,
                  reference_count: 1,
                  reference_group_count: 1,
                  context_tiers: [],
                  updated_at_ms: 0,
                  can_reset: true,
                  can_delete: false,
                },
              },
            ],
          },
        ],
      }),
    )
  })
  return { requested, release }
}

test('delayed price lookup preserves drafts edited while waiting', async ({ page }) => {
  await installScheduleRoutes(page)
  const lookup = await delayPriceLookup(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await page.getByRole('button', { name: 'Price', exact: true }).click()
  await lookup.requested
  await page.locator('#priority-0').fill('3')
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  lookup.release()
  await expect(page).toHaveURL(/selected_price_id=7/)
  expect(new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
  await expect(page.locator('#priority-0')).toHaveValue('3')
})

test('delayed price lookup cannot navigate back after leaving schedule', async ({ page }) => {
  await installScheduleRoutes(page)
  const lookup = await delayPriceLookup(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await page.getByRole('button', { name: 'Price', exact: true }).click()
  await lookup.requested
  await page.getByRole('link', { name: 'Request logs', exact: true }).click()
  await expect(page).toHaveURL(/\/logs/)
  lookup.release()
  await page.waitForLoadState('networkidle')
  await expect(page).toHaveURL(/\/logs/)
})

test('loads the index, canonicalizes junk params, and renders the detail table', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker&junk=1&schedule_row=bogus')
  await waitForScheduleDetailReady(page)

  // Junk params are stripped; the valid model context stays.
  await expect.poll(() => new URL(page.url()).search).toBe('?schedule_model=worker')
  await expect(rows(page)).toHaveCount(2)
  await expect(page.getByRole('columnheader')).toHaveCount(6)
})

test('model selector commits schedule_model through the canonical query', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page)

  await page.getByRole('button', { name: 'worker', exact: true }).click()

  await expect(page).toHaveURL(/schedule_model=worker/)
  await waitForScheduleDetailReady(page)
  await expect(rows(page)).toHaveCount(2)
})

test('explains how to begin before a scheduling model is selected', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page)
  const selectModelPrompt = page
    .getByRole('heading', { name: 'Select a model', exact: true })
    .locator('..')
  await expect(selectModelPrompt).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Schedule details' })).toHaveCount(0)
  await page.getByRole('button', { name: 'worker', exact: true }).click()
  await waitForScheduleDetailReady(page)
  await expect(selectModelPrompt).toHaveCount(0)
})

test('compact mobile uses 205–240px cards and 44px settings and actions without an inline model index', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await expect(page.getByRole('textbox', { name: 'External model', exact: true })).not.toBeVisible()
  await expect(page.getByRole('button', { name: 'worker-b', exact: true })).not.toBeVisible()
  const row = rows(page).first()
  const box = await row.boundingBox()
  expect(box!.height).toBeGreaterThanOrEqual(205)
  expect(box!.height).toBeLessThanOrEqual(240)
  for (const control of [
    row.getByRole('spinbutton', { name: /^Priority model-a(?: · |$)/ }),
    row.getByRole('spinbutton', { name: /^Weight model-a(?: · |$)/ }),
    row.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
    row.getByRole('switch', { name: /^(?:Enable|Disable) entry model-a(?: · primary group)?$/ }),
    row.getByRole('button', { name: /More|更多/i }),
    row.getByRole('button', { name: 'Probe', exact: true }),
  ]) {
    const bounds = await control.boundingBox()
    expect(bounds!.width).toBeGreaterThanOrEqual(44)
    expect(bounds!.height).toBeGreaterThanOrEqual(44)
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await expect(row.locator('summary')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Price', exact: true })).not.toBeVisible()
})

test('draft edits serialize to schedule_draft and Save issues the PATCH', async ({ page }) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)

  // Row order is priority-then-identity: index 0 is the '1:entry-1' row.
  await page.locator('#priority-0').fill('3')
  await expect(page).toHaveURL(/schedule_draft=/)
  await page.getByRole('button', { name: 'Save', exact: true }).click()

  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]!.snapshot_revision).toBe(11)
  expect(patches[0]!.external_model).toBe('worker')
  expect(patches[0]!.updates).toContainEqual(
    expect.objectContaining({ group_id: 1, entry_id: 'entry-1', priority: 3 }),
  )
  await expect(page).not.toHaveURL(/schedule_draft=/)
  await expect(page.getByText('Saved', { exact: true })).toBeVisible()
  await expect(page.getByText('Unsaved changes', { exact: true })).toHaveCount(0)
})

test('compact model index is 180px at wide desktop and collapsed below 1440px', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const search = page.getByRole('textbox', { name: 'External model', exact: true })
  const model = page
    .getByTestId('schedule-model-sidebar')
    .getByRole('button', { name: 'worker', exact: true })
  const table = page.getByRole('table', { name: 'Schedule detail' })
  const modelBounds = await model.boundingBox()
  const tableBounds = await table.boundingBox()
  expect(modelBounds!.width).toBeGreaterThanOrEqual(176)
  expect(modelBounds!.width).toBeLessThanOrEqual(180)
  expect(modelBounds!.x + modelBounds!.width).toBeLessThanOrEqual(tableBounds!.x)
  await expect(search).toBeVisible()
  for (const width of [1439, 1024, 768, 390]) {
    await page.setViewportSize({ width, height: 900 })
    await expect(search).not.toBeVisible()
    await expect(page.getByRole('button', { name: 'worker-b', exact: true })).not.toBeVisible()
    await expect(rows(page).first()).toBeVisible()
    const selector = page.getByTestId('schedule-model-selector')
    await expect(selector).toBeVisible()
    await selector.click()
    const current = page.getByRole('button', { name: 'worker', exact: true })
    await expect(current).toHaveAttribute('aria-pressed', 'true')
    await expect(page.getByRole('button', { name: 'worker-b', exact: true })).toHaveAttribute(
      'aria-pressed',
      'false',
    )
    await page.keyboard.press('Escape')
    await expect(selector).toBeFocused()
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  }
})

test('search with no match offers a distinct empty message and can recover', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page)
  await page.getByRole('textbox', { name: 'External model', exact: true }).fill('unknown-model')
  await expect(
    page.getByText('No matching models', { exact: true }).filter({ visible: true }),
  ).toBeVisible()
  await page.getByRole('textbox', { name: 'External model', exact: true }).fill('')
  await expect(page.getByRole('button', { name: 'worker', exact: true })).toBeVisible()
})

test('empty model index offers import instead of asking to select a missing model', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await page.route('**/api/model-route/schedule', async (route) => {
    await route.fulfill(response({ items: [] }))
  })
  await openSchedule(page)
  await expect(
    page.getByText('No models available', { exact: true }).filter({ visible: true }),
  ).toBeVisible()
  await expect(
    page.getByText('Select a model', { exact: true }).filter({ visible: true }),
  ).not.toBeVisible()
  await page.getByRole('button', { name: 'Import credentials', exact: true }).click()
  await expect(page).toHaveURL(/\/import/)
})

test('entry enable toggle preserves unsaved priority draft', async ({ page }) => {
  const { patches } = await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await page.locator('#priority-0').fill('3')
  await expect(page).toHaveURL(/schedule_draft=/)
  const draft = new URL(page.url()).searchParams.get('schedule_draft')
  await page
    .getByRole('switch', { name: /^(?:Enable|Disable) entry model-a(?: · primary group)?$/ })
    .click()
  await expect.poll(() => patches.length).toBe(1)
  await expect.poll(() => new URL(page.url()).searchParams.get('schedule_draft')).toBe(draft)
  await expect(page.locator('#priority-0')).toHaveValue('3')
  await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeEnabled()
})

test('revision conflict keeps drafts visible and surfaces the conflict state', async ({ page }) => {
  await installScheduleRoutes(page, { patchOutcome: 'conflict' })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)

  await page.locator('#priority-0').fill('3')
  await page.getByRole('button', { name: 'Save', exact: true }).click()

  await expect(
    page.getByText('The configuration changed. Refresh and try again.').first(),
  ).toBeVisible()
  // The draft stays editable — the input keeps its edited value.
  await expect(page.locator('#priority-0')).toHaveValue('3')
})

test('detail error state renders and empty detail shows the no-entries state', async ({ page }) => {
  await installScheduleRoutes(page, { detailOutcome: 'error' })
  await openSchedule(page, '?schedule_model=worker')
  const detail = page.getByRole('region', { name: 'Schedule details' })
  // Classic `errorMessage` prefers the thrown error message over the fallback.
  await expect(detail.getByRole('alert')).toBeVisible()
  await expect(detail.getByRole('button', { name: 'Refresh' })).toBeVisible()
})

test('access_key principal sees the read-only surface without scheduling controls', async ({
  page,
}) => {
  await installScheduleRoutes(page, { principalType: 'access_key' })
  await openSchedule(page)
  await expect(page.getByTestId('schedule-read-only')).toBeVisible()
  await expect(page.getByTestId('schedule-panel')).toHaveCount(0)
})

test('read-only model search updates immediately but debounces the query and page together', async ({
  page,
}) => {
  await installScheduleRoutes(page, { principalType: 'access_key' })
  const requests: string[] = []
  await page.route('**/api/models?**', async (route) => {
    requests.push(route.request().url())
    await route.fulfill(response(emptyModelCollection()))
  })
  await openSchedule(page, '?schedule_model=worker')
  const input = page.getByRole('textbox', { name: 'Model' })
  await expect(input).toHaveValue('worker')
  const initialRequestCount = requests.length
  await input.fill('worker-b')
  await expect(input).toHaveValue('worker-b')
  await page.waitForTimeout(100)
  expect(requests.length).toBe(initialRequestCount)
  await expect.poll(() => requests.length).toBe(initialRequestCount + 1)
  expect(new URL(requests.at(-1)!).searchParams.get('q')).toBe('worker-b')
  expect(new URL(requests.at(-1)!).searchParams.get('page')).toBe('1')
})

test('read-only model collection errors use a banner and can retry', async ({ page }) => {
  await installScheduleRoutes(page, { principalType: 'access_key' })
  let attempts = 0
  await page.route('**/api/models?**', async (route) => {
    attempts += 1
    await route.fulfill(attempts === 1 ? response({}, 500) : response(emptyModelCollection()))
  })
  await openSchedule(page, '?schedule_model=worker')
  const banner = page.getByText('Unable to load the model schedule index.', { exact: true })
  await expect(banner).toBeVisible()
  await page.getByRole('button', { name: 'Retry', exact: true }).click()
  await expect(banner).toHaveCount(0)
  expect(attempts).toBe(2)
})

test('review regression Stay cancels pending model state before subsequent draft edits', async ({
  page,
}) => {
  test.setTimeout(20_000)
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  const guard = modelSwitchDialog(page)
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await page.locator('#weight-0').fill('37')
  await expect(guard).not.toBeVisible()
  await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
  await expect
    .poll(() => {
      const raw = new URL(page.url()).searchParams.get('schedule_draft')
      return raw ? JSON.parse(raw) : null
    })
    .toEqual({ '1:entry-1': { reasoning_effort: 'high', weight: 37 } })
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
})

test('review regression late save refresh cannot resurrect schedule after leaving', async ({
  page,
}) => {
  test.setTimeout(20_000)
  await installScheduleRoutes(page)
  let saved = false
  let postSaveReads = 0
  let refreshing = false
  let completed = false
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })

  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() === 'PATCH') saved = true
    await route.fallback()
  })
  await page.route('**/api/model-route/schedule/detail?*', async (route) => {
    if (!saved) return route.fallback()
    postSaveReads += 1
    if (postSaveReads < 2) return route.fallback()
    refreshing = true
    await gate
    await route.fulfill(response({ ...detailForModel('worker'), snapshot_revision: 12 }))
    completed = true
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  await page.getByRole('link', { name: 'Request logs', exact: true }).click()
  await modelSwitchDialog(page)
    .getByRole('button', { name: 'Save and continue', exact: true })
    .click()
  try {
    await expect.poll(() => refreshing).toBe(true)
    await expect(page).toHaveURL(/\/logs/)
  } finally {
    release()
  }
  await expect.poll(() => completed).toBe(true)
  await page.waitForLoadState('networkidle')
  await expect(page).toHaveURL(/\/logs/)
  await expect(page.getByTestId('schedule-page')).not.toBeVisible()
})

test('review regression same-model price history Back still guards reasoning drafts', async ({
  page,
}) => {
  test.setTimeout(20_000)
  await installScheduleRoutes(page)
  const lookup = await delayPriceLookup(page)
  let priceRequested = false
  void lookup.requested.then(() => {
    priceRequested = true
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await moreButton(page).click()
  await page.getByRole('button', { name: 'Price', exact: true }).click()
  await expect.poll(() => priceRequested).toBe(true)
  lookup.release()
  await expect(page).toHaveURL(/selected_price_id=7/)
  // The drawer may show its mocked load error; closing it still exercises the real history entry.
  const drawer = page
    .getByRole('dialog')
    .filter({ has: page.getByRole('button', { name: 'Close', exact: true }) })
  await drawer.getByRole('button', { name: 'Close', exact: true }).click()
  await expect(page).not.toHaveURL(/selected_price_id=/)
  await changeReasoning(page)
  const originalURL = page.url()
  await page.evaluate(() => window.history.back())
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await expect(page).toHaveURL(originalURL)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  await page.evaluate(() => window.history.back())
  await guard.getByRole('button', { name: 'Discard and continue', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker/)
  await expect(page).not.toHaveURL(/schedule_draft=/)
})

test('review regression URL echo preserves an invalid raw priority alongside reasoning and weight', async ({
  page,
}) => {
  test.setTimeout(20_000)
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await changeReasoning(page)
  const priority = page.locator('#priority-0')
  await priority.fill('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  await page.locator('#weight-0').fill('37')
  await expect
    .poll(() => {
      const raw = new URL(page.url()).searchParams.get('schedule_draft')
      return raw ? JSON.parse(raw) : null
    })
    .toEqual({ '1:entry-1': { reasoning_effort: 'high', weight: 37 } })
  await expect(priority).toHaveValue('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled()
})

test('review regression invalid-only numeric edit remains discardable and guarded without URL draft', async ({
  page,
}) => {
  test.setTimeout(20_000)
  let revision = 11
  await installScheduleRoutes(page, {
    projectDetail: (model) => ({ ...detailForModel(model), snapshot_revision: revision }),
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const priority = page.locator('#priority-0')
  await priority.fill('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  await expect(page).not.toHaveURL(/schedule_draft=/)
  const unloadPrevented = await page.evaluate(() => {
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    return event.defaultPrevented
  })
  await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'Discard changes', exact: true })).toBeVisible()
  expect(unloadPrevented).toBe(true)
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  const guard = modelSwitchDialog(page)
  await expect(guard).toBeVisible()
  await expect(guard.getByRole('button', { name: 'Save and continue', exact: true })).toBeDisabled()
  await guard.getByRole('button', { name: 'Stay on this model', exact: true }).click()
  await expect(priority).toHaveValue('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  revision = 12
  let refreshed = false
  page.on('response', async (response) => {
    if (new URL(response.url()).pathname === '/api/model-route/schedule/detail') {
      refreshed = (await response.json()).data.snapshot_revision === 12
    }
  })
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect.poll(() => refreshed).toBe(true)
  await expect(priority).toHaveValue('0')
  await expect(priority).toHaveAttribute('aria-invalid', 'true')
  await expect(page.getByRole('button', { name: 'Save', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'worker-b', exact: true }).click()
  await guard.getByRole('button', { name: 'Discard and continue', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker-b/)
})

for (const action of ['Save and continue', 'Discard and continue'] as const) {
  test(`review regression same-model Back ${action} never revives an older reasoning draft`, async ({
    page,
  }) => {
    test.setTimeout(20_000)
    const state: ScheduleRoutes = await installScheduleRoutes(page, {
      projectDetail: (model) => {
        const detail = detailForModel(model)
        const saved = state.patches
          .at(-1)
          ?.updates.find((update) => update.reasoning_effort !== undefined)
        if (saved) {
          detail.snapshot_revision = 12
          detail.groups[0]!.entries[0]!.reasoning.configured = saved.reasoning_effort ?? null
          detail.groups[0]!.entries[0]!.reasoning.effective = saved.reasoning_effort ?? null
          detail.groups[0]!.entries[0]!.reasoning.source = 'entry'
        }
        return detail
      },
    })
    const lookup = await delayPriceLookup(page)
    let priceRequested = false
    void lookup.requested.then(() => {
      priceRequested = true
    })
    await openSchedule(page, '?schedule_model=worker')
    await waitForScheduleDetailReady(page)
    await changeReasoning(page, 'high')
    await expect(page).toHaveURL(/schedule_draft=/)
    const oldDraft = new URL(page.url()).searchParams.get('schedule_draft')
    await moreButton(page).click()
    await page.getByRole('button', { name: 'Price', exact: true }).click()
    await expect.poll(() => priceRequested).toBe(true)
    lookup.release()
    await expect(page).toHaveURL(/selected_price_id=7/)
    const drawer = page
      .getByRole('dialog')
      .filter({ has: page.getByRole('button', { name: 'Close', exact: true }) })
    await drawer.getByRole('button', { name: 'Close', exact: true }).click()
    await expect(page).not.toHaveURL(/selected_price_id=/)
    await changeReasoning(page, 'low')
    await expect
      .poll(() => new URL(page.url()).searchParams.get('schedule_draft'))
      .not.toBe(oldDraft)
    await page.evaluate(() => window.history.back())
    const guard = modelSwitchDialog(page)
    await expect(guard).toBeVisible()
    await guard.getByRole('button', { name: action, exact: true }).click()
    await expect(page).not.toHaveURL(/schedule_draft=/)
    await expect(guard).not.toBeVisible()
    const reasoning = page.getByRole('combobox', {
      name: /Reasoning policy model-a.*primary group/,
    })
    await expect(reasoning).not.toContainText('high')
    if (action === 'Save and continue') {
      await expect.poll(() => state.patches.length).toBe(1)
      expect(state.patches[0]!.updates).toEqual([
        { group_id: 1, entry_id: 'entry-1', reasoning_effort: 'low' },
      ])
      await expect(reasoning).toContainText('low')
    } else {
      expect(state.patches).toHaveLength(0)
      await expect(reasoning).not.toContainText('low')
    }
  })
}

test('review regression reverted numeric input adopts a newer server value on refresh', async ({
  page,
}) => {
  test.setTimeout(20_000)
  let revision = 11
  let serverPriority = 1
  let refreshed = false
  await installScheduleRoutes(page, {
    projectDetail: (model) => {
      const detail = detailForModel(model)
      detail.snapshot_revision = revision
      detail.groups[0]!.entries[0]!.priority = serverPriority
      if (serverPriority !== 1) {
        // Configured shares normalize within each priority tier, not globally.
        // The disabled group is excluded from the distribution entirely, so its
        // row holds no configured share (internal/control/route_inspect.go
        // `configuredEntryShares`).
        detail.groups[0]!.entries[0]!.configured_share = 1
        detail.groups[1]!.entries[0]!.configured_share = 0
      }
      return detail
    },
  })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const priority = page.getByRole('spinbutton', { name: /^Priority model-a(?: · |$)/ })
  await expect(priority).toHaveValue('1')
  await priority.fill('2')
  await expect(page).toHaveURL(/schedule_draft=/)
  await priority.fill('1')
  await expect(page).not.toHaveURL(/schedule_draft=/)
  await expect(page.getByRole('button', { name: 'Discard changes', exact: true })).not.toBeVisible()
  revision = 12
  serverPriority = 4
  page.on('response', async (response) => {
    if (new URL(response.url()).pathname === '/api/model-route/schedule/detail') {
      refreshed = (await response.json()).data.snapshot_revision === 12
    }
  })
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect.poll(() => refreshed).toBe(true)
  await expect(priority).toHaveValue('4')
  await expect(priority).not.toHaveAttribute('aria-invalid', 'true')
  await expect(page).not.toHaveURL(/schedule_draft=/)
})

test('unknown schedule_model explains the empty state and can recover to worker', async ({
  page,
}) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=unknown-model')
  await expect(page.getByRole('heading', { name: 'No matching models', exact: true })).toBeVisible()
  await expect(page.getByRole('table', { name: 'Schedule detail' })).not.toBeVisible()
  await expect(page).toHaveURL(/schedule_model=unknown-model/)
  await page.getByRole('button', { name: 'worker', exact: true }).click()
  await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
  await waitForScheduleDetailReady(page)
  await expect(rows(page)).toHaveCount(2)
})

test('candidate layout aligns headings and prioritizes model width without losing mobile controls', async ({
  page,
}, testInfo) => {
  const model = 'claude-3-7-sonnet-20250219'
  await installScheduleRoutes(page, {
    projectDetail: (name) => {
      const detail = detailForModel(name)
      detail.groups[0]!.entries[0]!.model_id = model
      return detail
    },
  })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await openSchedule(page, '?schedule_model=worker')
  const table = page.locator('[data-schedule-candidates]')
  await expect(table).toBeVisible()
  await expect(page.locator('summary').filter({ hasText: '调度与统计说明' })).toHaveCount(0)
  const headers = table.getByRole('columnheader')
  const alignment = await headers.evaluateAll((elements) =>
    elements.map((element) => ({
      align: getComputedStyle(element).textAlign,
      justify: getComputedStyle(element).justifyContent,
      children: [...element.children].map((child) => getComputedStyle(child).textAlign),
    })),
  )
  expect(alignment.map((item) => item.align)).toEqual(['start', ...Array(5).fill('center')])
  expect(alignment[5]!.justify).toBe('center')
  expect(alignment[3]!.children).toEqual(['center', 'center', 'center'])
  const widths = await rows(page)
    .first()
    .getByRole('cell')
    .evaluateAll((cells) => cells.map((cell) => cell.getBoundingClientRect().width))
  expect(widths[0]!).toBeGreaterThan(widths[1]! * 1.5)
  expect(widths[0]!).toBeGreaterThan(widths[2]! * 1.5)
  const modelLines = await rows(page)
    .first()
    .getByText(model, { exact: true })
    .evaluate((element) => {
      const style = getComputedStyle(element)
      return element.getBoundingClientRect().height / parseFloat(style.lineHeight)
    })
  expect(modelLines).toBeLessThan(1.5)
  await page.screenshot({ path: testInfo.outputPath('candidates-desktop.png'), fullPage: true })

  await page.setViewportSize({ width: 390, height: 900 })
  await expect(headers.first()).toBeHidden()
  await expect(rows(page).first().getByText(model, { exact: true })).toBeVisible()
  await expect(rows(page).first().getByRole('spinbutton').first()).toBeVisible()
  await expect(rows(page).first().getByRole('switch')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await page.screenshot({ path: testInfo.outputPath('candidates-mobile.png'), fullPage: true })
})

test('compact model selector supports search, ArrowDown Enter and Escape focus restoration', async ({
  page,
}, testInfo) => {
  await installScheduleRoutes(page)
  await page.setViewportSize({ width: 900, height: 900 })
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  const trigger = page.getByTestId('schedule-model-selector')
  await trigger.focus()
  await trigger.press('Enter')
  const picker = page.getByRole('dialog', { name: 'Select a model', exact: true })
  const search = picker.getByRole('textbox', { name: 'External model', exact: true })
  await search.fill('worker-b')
  await expect(picker.getByRole('button', { name: 'worker', exact: true })).toHaveCount(0)
  const next = picker.getByRole('button', { name: 'worker-b', exact: true })
  await expect(next).toHaveAttribute('aria-pressed', 'false')
  await search.press('ArrowDown')
  await expect(next).toBeFocused()
  await next.press('Enter')
  await expect(page).toHaveURL(/schedule_model=worker-b/)
  await expect(picker).not.toBeVisible()
  await trigger.click()
  await expect(picker.getByRole('button', { name: 'worker-b', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  )
  await search.fill('worker')
  await search.press('ArrowDown')
  const current = picker.getByRole('button', { name: 'worker', exact: true })
  await expect(current).toBeFocused()
  await current.press('Enter')
  await expect(page).toHaveURL(/schedule_model=worker(?:&|$)/)
  await trigger.click()
  await search.fill('no-match')
  await expect(picker.getByText('No matching models', { exact: true })).toBeVisible()
  await search.press('Escape')
  await expect(picker).not.toBeVisible()
  await expect(trigger).toBeFocused()

  const directory = testInfo.outputPath('schedule-product')
  await mkdir(directory, { recursive: true })
  const measurements = []
  for (const { width, theme, locale } of [
    { width: 1440, theme: 'light', locale: 'en-US' },
    { width: 900, theme: 'light', locale: 'en-US' },
    { width: 390, theme: 'light', locale: 'en-US' },
    { width: 1440, theme: 'dark', locale: 'en-US' },
    { width: 1440, theme: 'light', locale: 'zh-CN' },
    { width: 390, theme: 'light', locale: 'zh-CN' },
  ] as const) {
    await page.setViewportSize({ width, height: 900 })
    await page.evaluate(
      ({ theme, locale }) => {
        localStorage.setItem('gpt-load.theme', theme)
        localStorage.setItem('gpt-load.locale', locale)
      },
      { theme, locale },
    )
    await page.reload()
    await waitForScheduleTable(page)
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
    if (locale === 'zh-CN') {
      // Long localized eligibility copy renders in both layouts; the header row
      // only exists at >=768px (`rowHeader` is display:none in the narrow card).
      await expect(rows(page).first().getByRole('cell').nth(1)).toContainText('可调度')
      await expect(rows(page).nth(1).getByRole('cell').nth(1)).toContainText('分组已停用')
      if (width >= 768) {
        await expect(page.getByRole('columnheader').nth(1)).toHaveText('状态')
        await expect(page.getByRole('columnheader').nth(4)).toContainText('同级配置占比')
      }
    }
    // Fixture truth: the enabled group owns the tier, the disabled group none.
    await expect(rows(page).first().getByRole('cell').nth(4)).toContainText('100.0%')
    await expect(rows(page).nth(1).getByRole('cell').nth(4)).toContainText('0.0%')
    const geometry = await rows(page).evaluateAll((elements) => ({
      viewport: window.innerWidth,
      documentWidth: document.documentElement.scrollWidth,
      rows: elements.map((element) => {
        const rect = element.getBoundingClientRect()
        return { width: rect.width, height: rect.height }
      }),
    }))
    expect(geometry.documentWidth).toBeLessThanOrEqual(width)
    for (const row of geometry.rows) {
      expect(row.height).toBeGreaterThanOrEqual(width < 768 ? 205 : 58)
      expect(row.height).toBeLessThanOrEqual(width < 768 ? 240 : 84)
    }
    const screenshot = `${directory}/schedule-${width}-${theme}-${locale}.png`
    await page.screenshot({ path: screenshot, fullPage: true })
    measurements.push({ width, theme, locale, screenshot, ...geometry })
  }
  const evidence = JSON.stringify(measurements, null, 2)
  await writeFile(`${directory}/measurements.json`, evidence)
  await testInfo.attach('compact-product-geometry', {
    body: evidence,
    contentType: 'application/json',
  })
})

test('schedule_row deep link selects the target row', async ({ page }) => {
  await installScheduleRoutes(page)
  await openSchedule(page, '?schedule_model=worker&schedule_row=2%3Aentry-2')
  await waitForScheduleDetailReady(page)

  await expect(rowSelection(page.locator('[data-row-key="2:entry-2"]'))).toHaveAttribute(
    'aria-pressed',
    'true',
  )
})

test('group and schedule edit the same entry scheduling fields', async ({ page }) => {
  await mockGroupModels(page, { models: [{ id: 'model-a' }] })
  const row = {
    id: 'model-a',
    alias: '',
    alias_enabled: false,
    client_model: 'model-a',
    test_alias: 'abc123',
    concurrency_limit: 0,
    weight: null,
    priority: null,
    pricing_status: 'configured',
    entry_id: 'entry-1',
    reasoning_effort: '',
    enabled: true,
  }
  await page.route('**/api/groups/1/models?**', async (route) => {
    if (route.request().method() === 'PUT')
      Object.assign(row, route.request().postDataJSON().models[0])
    await route.fulfill(response({ items: [row], total: 1, pending: 0 }))
  })
  await page.route('**/api/model-route/schedule/detail*', async (route) => {
    const detail = detailForModel('worker')
    detail.groups[0]!.entries[0]!.enabled = row.enabled
    detail.groups[0]!.entries[0]!.reasoning.configured = row.reasoning_effort || null
    detail.groups[0]!.entries[0]!.reasoning.effective = row.reasoning_effort || null
    detail.groups[0]!.entries[0]!.reasoning.source = row.reasoning_effort
      ? 'entry'
      : 'provider_default'
    await route.fulfill(response(detail))
  })
  await page.route('**/api/model-route/schedule', async (route) => {
    if (route.request().method() === 'PATCH') {
      const update = route.request().postDataJSON().updates[0]
      if (update.reasoning_effort !== undefined)
        row.reasoning_effort = update.reasoning_effort ?? ''
      if (update.enabled !== undefined) row.enabled = update.enabled
      await route.fulfill(response({ snapshot_revision_new: 12, detail: null }))
    } else {
      await route.fulfill(
        response({
          items: [
            {
              external_model: 'worker',
              protocol: 'openai-completions',
              operation: 'chat_completion',
              candidate_count: 2,
              group_count: 2,
              cooled_candidates: 0,
              blacklisted_candidates: 0,
            },
          ],
        }),
      )
    }
  })
  await page.goto('/groups/1?tab=models')
  const groupReasoning = page.getByRole('combobox', { name: 'Reasoning policy for model-a' })
  await groupReasoning.click()
  await page.getByRole('option', { name: 'high', exact: true }).click()
  await page.getByLabel('Enable model model-a').uncheck()
  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect.poll(() => row.reasoning_effort).toBe('high')
  expect(row.enabled).toBe(false)
  await openSchedule(page, '?schedule_model=worker')
  await waitForScheduleDetailReady(page)
  await expect(
    page.getByRole('combobox', { name: /Reasoning policy model-a.*primary group/ }),
  ).toContainText('high')
  const switcher = page.getByRole('switch', { name: /^Enable entry model-a/ })
  await expect(switcher).not.toBeChecked()
  await switcher.click()
  await expect.poll(() => row.enabled).toBe(true)
  await changeReasoning(page, 'low')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(() => row.reasoning_effort).toBe('low')
  await page.goto('/groups/1?tab=models')
  await expect(groupReasoning).toContainText('low')
  await expect(page.getByLabel('Enable model model-a')).toBeChecked()
})
