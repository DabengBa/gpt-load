import { expect, test } from '@playwright/test'
import { mockGroupModels } from './fixtures/group-models-mock'

test('group row edits scheduling and discard restores the saved values', async ({ page }) => {
  const { puts } = await mockGroupModels(page, { models: [{ id: 'model-a' }] })
  await page.goto('/groups/1?tab=models')
  const reasoning = page.getByLabel('Reasoning policy for model-a')
  const enabled = page.getByLabel('Enable model model-a')
  await expect(reasoning).toHaveValue('')
  await expect(enabled).toBeChecked()
  await reasoning.selectOption('high')
  await enabled.uncheck()
  await page.getByRole('button', { name: 'Discard', exact: true }).click()
  await expect(reasoning).toHaveValue('')
  await expect(enabled).toBeChecked()
  await reasoning.selectOption('low')
  await enabled.uncheck()
  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect.poll(() => puts.length).toBe(1)
  expect(puts[0]).toMatchObject({
    models: [{ id: 'model-a', reasoning_effort: 'low', enabled: false }],
  })
})

test('failed save refreshes server state without discarding the draft', async ({ page }) => {
  await mockGroupModels(page, { models: [{ id: 'model-a' }] })
  let gets = 0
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
    entry_id: 'entry1',
    reasoning_effort: '',
    enabled: true,
  }
  await page.route('**/api/groups/1/models?**', async (route) => {
    if (route.request().method() === 'GET') {
      gets++
      await route.fulfill({
        json: { code: 0, message: 'ok', data: { items: [row], total: 1, pending: 0 } },
      })
    } else {
      row.reasoning_effort = 'medium'
      await route.fulfill({ status: 500, json: { code: 'ERROR', message: 'failed', data: null } })
    }
  })
  await page.goto('/groups/1?tab=models')
  const reasoning = page.getByLabel('Reasoning policy for model-a')
  await reasoning.selectOption('high')
  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect(page.getByText(/save outcome is uncertain/i)).toBeVisible()
  await expect.poll(() => gets).toBeGreaterThan(1)
  await expect(reasoning).toHaveValue('high')
  await page.getByRole('button', { name: 'Discard draft and review server' }).click()
  await expect(reasoning).toHaveValue('medium')
})

test('schedule controls remain operable at mobile width', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await mockGroupModels(page, { models: [{ id: 'model-a' }] })
  await page.goto('/groups/1?tab=models')
  const reasoning = page.getByLabel('Reasoning policy for model-a')
  await reasoning.selectOption('medium')
  await page.getByLabel('Enable model model-a').uncheck()
  await expect(reasoning).toHaveValue('medium')
  await expect(page.getByLabel('Enable model model-a')).not.toBeChecked()
})

test('conflicting remote edits block retry until the server state is reviewed', async ({
  page,
}) => {
  await mockGroupModels(page, { models: [{ id: 'model-a' }] })
  let puts = 0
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
    entry_id: 'entry1',
    reasoning_effort: '',
    enabled: true,
  }
  await page.route('**/api/groups/1/models?**', async (route) => {
    if (route.request().method() === 'PUT') {
      puts++
      if (puts === 1) {
        row.reasoning_effort = 'medium'
        return route.fulfill({
          status: 500,
          json: { code: 'ERROR', message: 'failed', data: null },
        })
      }
      expect(route.request().postDataJSON().models[0].reasoning_effort).toBe('high')
      row.reasoning_effort = 'high'
    }
    await route.fulfill({
      json: { code: 0, message: 'ok', data: { items: [row], total: 1, pending: 0 } },
    })
  })
  await page.goto('/groups/1')
  await page.getByLabel('Reasoning policy for model-a').selectOption('high')
  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Discard draft and review server' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Save settings', exact: true })).toBeDisabled()
  expect(puts).toBe(1)
  await page.getByRole('button', { name: 'Discard draft and review server' }).click()
  await expect(page.getByLabel('Reasoning policy for model-a')).toHaveValue('medium')
})

test('aliases of the same model have distinct accessible scheduling controls', async ({ page }) => {
  await mockGroupModels(page, {
    models: [
      { id: 'model-a', alias: 'first', alias_enabled: true },
      { id: 'model-a', alias: 'second', alias_enabled: true },
      { id: 'model-b', alias: 'first', alias_enabled: true },
    ],
  })
  await page.goto('/groups/1')
  for (const name of ['model-a (first)', 'model-a (second)', 'model-b (first)']) {
    await expect(page.getByLabel(`Reasoning policy for ${name}`, { exact: true })).toHaveCount(1)
    await expect(page.getByLabel(`Enable model ${name}`, { exact: true })).toHaveCount(1)
  }
})

test('unified settings and model edits use a single combined write', async ({ page }) => {
  const { puts } = await mockGroupModels(page, { models: [{ id: 'model-a' }], extraChannel: true })
  const requests: unknown[] = []
  let separateSettingsWrites = 0
  await page.route('**/api/groups/1/configuration', async (route) => {
    requests.push(route.request().postDataJSON())
    await route.fulfill({ status: 500, json: { code: 'ERROR', message: 'failed', data: null } })
  })
  page.on('request', (request) => {
    if (request.method() === 'PUT' && new URL(request.url()).pathname === '/api/groups/1/settings')
      separateSettingsWrites++
  })
  await page.goto('/groups/1')
  await page.getByRole('button', { name: 'Connection settings' }).click()
  await page
    .getByRole('dialog', { name: 'Connection settings' })
    .getByRole('combobox', { name: 'Channel', exact: true })
    .selectOption('gemini')
  await page
    .getByRole('dialog', { name: 'Connection settings' })
    .getByRole('button', { name: 'Close' })
    .click()
  await page.getByLabel('Reasoning policy for model-a').selectOption('high')
  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect.poll(() => requests.length).toBe(1)
  expect(requests[0]).toMatchObject({
    settings: { channel_id: 'gemini' },
    models: [{ id: 'model-a', reasoning_effort: 'high' }],
  })
  expect(puts).toHaveLength(0)
  expect(separateSettingsWrites).toBe(0)
})

test('reasoning options follow the unsaved target channel', async ({ page }) => {
  await mockGroupModels(page, { models: [{ id: 'model-a' }], extraChannel: true })
  await page.goto('/groups/1')
  const reasoning = page.getByLabel('Reasoning policy for model-a')
  await expect(reasoning.locator('option[value="none"]')).toHaveCount(1)
  await expect(page.getByText('Probe protocol', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Connection settings' }).click()
  await page
    .getByRole('dialog', { name: 'Connection settings' })
    .getByRole('combobox', { name: 'Channel', exact: true })
    .selectOption('gemini')
  await page
    .getByRole('dialog', { name: 'Connection settings' })
    .getByRole('button', { name: 'Close' })
    .click()
  await expect(reasoning.locator('option[value="none"]')).toHaveCount(0)
  await expect(page.getByText('Probe protocol', { exact: true })).toBeVisible()
})

for (const failure of ['lost-response', 'models-get', 'settings-get'] as const) {
  test(`combined commit ${failure} recovers settings before discard`, async ({ page }) => {
    await mockGroupModels(page, { models: [{ id: 'model-a' }], extraChannel: true })
    await page.goto('/groups/1')
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const channel = page.getByRole('combobox', { name: 'Channel', exact: true })
    await expect(channel.locator('option[value="gemini"]')).toHaveText('Gemini')
    const serverSettings = await page.evaluate(async () =>
      (await fetch('/api/groups/1/settings?include=site_info')).json(),
    )
    let committed = false
    let failedModelGet = false
    let modelGetsAfterCommit = 0
    let settingsRefreshes = 0
    let allowSettingsRecovery = false
    await page.route('**/api/groups/1/settings?**', async (route) => {
      settingsRefreshes++
      if (failure === 'settings-get' && committed && !allowSettingsRecovery) {
        return route.fulfill({
          status: 500,
          json: { code: 'ERROR', message: 'failed', data: null },
        })
      }
      await route.fulfill({ json: serverSettings })
    })
    await page.route('**/api/groups/1/models?**', async (route) => {
      if (committed && route.request().method() === 'GET') modelGetsAfterCommit++
      if (
        failure === 'models-get' &&
        modelGetsAfterCommit === 2 &&
        !failedModelGet &&
        route.request().method() === 'GET'
      ) {
        failedModelGet = true
        return route.fulfill({
          status: 500,
          json: { code: 'ERROR', message: 'failed', data: null },
        })
      }
      await route.fallback()
    })
    await page.route('**/api/groups/1/configuration', async (route) => {
      committed = true
      serverSettings.data.channel_id = 'gemini'
      if (failure === 'lost-response') serverSettings.data.name = 'Concurrent name'
      if (failure !== 'models-get') return route.abort('failed')
      await route.fulfill({ json: serverSettings })
    })
    await channel.selectOption('gemini')
    await page
      .getByRole('dialog', { name: 'Connection settings' })
      .getByRole('button', { name: 'Close' })
      .click()
    await page.getByLabel('Reasoning policy for model-a').selectOption('high')
    await page.getByRole('button', { name: 'Save settings', exact: true }).click()
    await expect(
      page.getByRole('button', { name: 'Discard draft and review server' }),
    ).toBeVisible()
    if (failure === 'lost-response') {
      await page.getByRole('button', { name: 'Discard draft and review server' }).click()
      await expect(page.getByRole('button', { name: 'Save settings', exact: true })).toBeDisabled()
      await expect(
        page.getByText(
          'Settings may have changed. Discard the settings draft and review the server values before saving.',
        ),
      ).toBeVisible()
    }
    if (failure === 'settings-get') {
      const alert = page.getByRole('alert').filter({ hasText: 'Could not refresh settings' })
      await expect(alert).toBeVisible()
      await expect(page.getByRole('button', { name: 'Save settings', exact: true })).toBeDisabled()
      await expect(
        page.getByLabel('Reasoning policy for model-a').locator('option[value="none"]'),
      ).toHaveCount(0)
      allowSettingsRecovery = true
      await alert.getByRole('button', { name: 'Retry' }).click()
      await expect(alert).toBeHidden()
    }
    await page.getByRole('button', { name: 'Discard', exact: true }).click()
    if (failure === 'lost-response')
      await expect(page.getByRole('textbox', { name: /^Name(?: Name)?$/ })).toHaveValue(
        'Concurrent name',
      )
    await expect(
      page.getByLabel('Reasoning policy for model-a').locator('option[value="none"]'),
    ).toHaveCount(0)
    if (failure !== 'models-get') expect(settingsRefreshes).toBeGreaterThan(0)
  })
}

for (const edited of ['reasoning', 'enabled'] as const) {
  test(`recovery retains remote unedited ${edited === 'reasoning' ? 'enabled' : 'reasoning'} on retry`, async ({
    page,
  }) => {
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
      entry_id: 'entry1',
      reasoning_effort: '',
      enabled: true,
    }
    const bodies: Record<string, unknown>[] = []
    await page.route('**/api/groups/1/models?**', async (route) => {
      if (route.request().method() === 'PUT') {
        bodies.push(route.request().postDataJSON().models[0])
        if (bodies.length === 1) {
          if (edited === 'reasoning') row.enabled = false
          else row.reasoning_effort = 'medium'
          return route.fulfill({
            status: 500,
            json: { code: 'ERROR', message: 'failed', data: null },
          })
        }
      }
      await route.fulfill({
        json: { code: 0, message: 'ok', data: { items: [row], total: 1, pending: 0 } },
      })
    })
    await page.goto('/groups/1')
    if (edited === 'reasoning')
      await page.getByLabel('Reasoning policy for model-a').selectOption('high')
    else await page.getByLabel('Enable model model-a').uncheck()
    await page.getByRole('button', { name: 'Save settings', exact: true }).click()
    await expect(
      page.getByRole('button', { name: 'Discard draft and review server' }),
    ).toBeVisible()
    await page.getByRole('button', { name: 'Save settings', exact: true }).click()
    await expect.poll(() => bodies.length).toBe(2)
    expect(bodies[1]).not.toHaveProperty(edited === 'reasoning' ? 'enabled' : 'reasoning_effort')
    expect(bodies[1][edited === 'reasoning' ? 'reasoning_effort' : 'enabled']).toBe(
      edited === 'reasoning' ? 'high' : false,
    )
  })
}
