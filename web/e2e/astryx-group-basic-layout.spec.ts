import { expect, test, type Page } from '@playwright/test'

import { mockGroupModels } from './fixtures/group-models-mock'

test('channel loading failure preserves current value and can be retried', async ({ page }) => {
  await setup(page)
  let unavailable = true
  await page.route('**/api/channels**', (route) => {
    if (unavailable) return route.fulfill({ status: 500, json: { code: 500, message: 'failed' } })
    return route.fallback()
  })
  await page.goto('/groups/1')
  const form = page.locator('#settings-general')
  const channel = form.getByRole('combobox', { name: 'Channel', exact: true })
  await expect(form.getByRole('alert')).toContainText('Unable to load channels')
  await expect(channel).toContainText('openai')
  await expect(channel).toHaveAttribute('aria-disabled', 'true')
  unavailable = false
  await form.getByRole('button', { name: 'Retry' }).click()
  await expect(channel).not.toHaveAttribute('aria-disabled', 'true')
  await expect(channel).toContainText('OpenAI')
  await expect(form.getByRole('alert')).toHaveCount(0)
})

async function chooseChannel(page: Page, name: string) {
  await page.getByRole('combobox', { name: 'Channel', exact: true }).click()
  await page.getByRole('option', { name, exact: true }).click()
}

async function setup(page: import('@playwright/test').Page) {
  await mockGroupModels(page)
  const runtime = {
    first_byte_timeout: 30,
    request_timeout: 60,
    stream_idle_timeout: 30,
    stream_total_timeout: 600,
    blacklist_threshold: 3,
    header_rules: { set: {}, remove: [] },
    affinity_enabled: false,
    responses_websocket_enabled: false,
    responses_reasoning_status_filter_enabled: false,
    parameter_overrides: [],
  }
  let settings = {
    name: 'Discovery Group',
    channel_id: 'openai',
    params: { base_url: 'https://upstream.example/v1' },
    provider_url: 'https://provider.example',
    enabled: true,
    site_access: { user_id: '', token_configured: false, site_root_url: '', snapshot: null },
    overrides: runtime,
    effective: {
      first_byte_timeout: 30,
      request_timeout: 60,
      stream_idle_timeout: 30,
      stream_total_timeout: 600,
      blacklist_threshold: 3,
      header_rules: { set: {}, remove: [] },
      affinity_enabled: false,
      responses_websocket_enabled: false,
      responses_reasoning_status_filter_enabled: false,
    },
    proxy: {
      configured_mode: 'inherit',
      effective_mode: 'direct',
      effective_source: 'default',
      has_auth: false,
    },
  }
  const requests: unknown[] = []
  let failNext = false
  let release: (() => void) | undefined
  let gate: Promise<void> | undefined
  await page.route('**/api/channels**', (route) =>
    route.fulfill({
      json: {
        code: 0,
        message: 'ok',
        data: {
          items: [
            {
              channel_id: 'openai',
              name: 'OpenAI',
              mark: 'OA',
              icon: 'openai',
              search_terms: [],
              description: '',
              default_base_url: 'https://api.openai.com',
              param_fields: [
                {
                  key: 'base_url',
                  label: 'URL',
                  input_kind: 'url',
                  required: true,
                  sensitive: false,
                  default_value: null,
                },
              ],
              credential_fields: [],
              connection: { credential_input: 'batch_text' },
              capabilities: { model_discovery: true, outbound_proxy: false },
              routes: [],
              client_protocols: [],
            },
            {
              channel_id: 'alternative',
              name: 'Alternative',
              mark: 'Alt',
              icon: 'openai',
              search_terms: [],
              description: '',
              default_base_url: 'https://alternative.example',
              param_fields: [
                {
                  key: 'base_url',
                  label: 'URL',
                  input_kind: 'url',
                  required: false,
                  sensitive: false,
                  default_value: null,
                },
                {
                  key: 'tenant',
                  label: 'Tenant',
                  input_kind: 'text',
                  required: false,
                  sensitive: false,
                  default_value: null,
                },
              ],
              credential_fields: [],
              connection: { credential_input: 'batch_text' },
              capabilities: { model_discovery: true, outbound_proxy: false },
              routes: [],
              client_protocols: [],
            },
          ],
          total: 2,
        },
      },
    }),
  )
  await page.route('**/api/groups/1/settings**', async (route) => {
    if (route.request().method() === 'PUT') {
      const body = route.request().postDataJSON()
      requests.push(body)
      if (gate) await gate
      if (failNext) {
        failNext = false
        return route.fulfill({ status: 500, json: { code: 500, message: 'failed' } })
      }
      settings = { ...settings, ...body }
    }
    return route.fulfill({ json: { code: 0, message: 'ok', data: settings } })
  })
  return {
    requests,
    fail: () => {
      failNext = true
    },
    hold: () => {
      gate = new Promise<void>((resolve) => {
        release = resolve
      })
    },
    release: () => {
      release?.()
      gate = undefined
    },
  }
}

for (const width of [390, 1440]) {
  test(`basic fields, provider link and switch at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 900 })
    await page.addInitScript(() => localStorage.setItem('gpt-load.theme', 'dark'))
    const api = await setup(page)
    await page.goto('/groups/1')
    const form = page.locator('#settings-general')
    const name = form.getByRole('textbox', { name: 'Name', exact: true })
    const upstream = form.getByRole('textbox', { name: 'Upstream URL' })
    const channel = form.getByRole('combobox', { name: 'Channel', exact: true })
    await expect(upstream).toBeVisible()
    await expect(upstream).toHaveValue('https://upstream.example/v1')
    await expect(form.getByRole('heading', { name: 'Site access details' })).toHaveCount(0)
    const provider = form.getByRole('textbox', { name: /Provider website/ })
    await expect(provider).toBeVisible({ timeout: 60_000 })
    const cardHeader = form.locator('header')
    await expect(
      cardHeader.getByRole('heading', { name: 'Basic & upstream configuration' }),
    ).toBeVisible()
    await expect(cardHeader.locator('[data-slot="site-access-summary"]')).toContainText(
      'Auto-refresh: 60m',
    )
    await expect(cardHeader.getByRole('button', { name: 'Sync', exact: true })).toBeDisabled()
    const disclosure = form.getByRole('button', { name: 'Expand site credentials' })
    await expect(disclosure).toHaveAttribute('aria-expanded', 'false')
    await disclosure.click()
    await expect(form.getByRole('textbox', { name: 'User ID' })).toBeVisible()
    await expect(form.getByLabel('Access token')).toHaveAttribute('type', 'password')
    await form.getByRole('button', { name: 'Collapse site credentials' }).click()
    await expect(form.getByRole('textbox', { name: 'User ID' })).toBeHidden()
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const dialog = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(dialog.getByRole('textbox', { name: 'Upstream URL' })).toHaveCount(0)
    await expect(dialog.getByRole('combobox', { name: 'Channel', exact: true })).toHaveCount(0)
    await expect(channel).toContainText('OpenAI')

    await expect(upstream).toHaveValue('https://upstream.example/v1')
    await expect(dialog.getByRole('textbox', { name: 'User ID' })).toBeVisible()
    await expect(dialog.getByLabel('Access token')).toHaveAttribute('type', 'password')
    await dialog.getByRole('button', { name: 'Close' }).click()
    await chooseChannel(page, 'Alternative')
    await expect(upstream).toHaveAttribute(
      'placeholder',
      'Default if empty: https://alternative.example',
    )
    await form.getByRole('button', { name: 'Fill default URL' }).click()
    await expect(upstream).toHaveValue('https://alternative.example')
    await page.getByRole('button', { name: 'Connection settings' }).click()
    await expect(dialog.getByRole('textbox', { name: 'Tenant' })).toBeVisible()
    await dialog.getByRole('button', { name: 'Close' }).click()
    await chooseChannel(page, 'OpenAI')
    await expect(page.getByRole('heading', { name: 'Site access', exact: true })).toHaveCount(0)
    const link = form.getByRole('link', {
      name: 'Open provider website https://provider.example in a new tab',
    })
    await expect(link).toHaveAttribute('href', 'https://provider.example')
    await expect(link).toHaveAttribute('target', '_blank')
    await expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    await expect(link).toHaveAttribute('title', /in a new tab/)
    await expect(link).toHaveText('')
    await expect(form.getByText('https://provider.example', { exact: true })).toHaveCount(0)
    const summary = form.locator('[data-slot="site-access-summary"]')
    await expect(summary).toContainText('Auto-refresh: 60m')

    await expect(
      page
        .locator('header')
        .filter({ has: page.locator('#group-detail-title') })
        .getByRole('link', { name: /Open provider website/ }),
    ).toHaveCount(0)
    const [a, base, d, c, p] = await Promise.all([
      name.boundingBox(),
      upstream.boundingBox(),
      link.boundingBox(),
      channel.boundingBox(),
      provider.boundingBox(),
    ])
    expect(a).not.toBeNull()
    expect(base).not.toBeNull()
    if (width === 1440) {
      expect(c!.x).toBeGreaterThan(a!.x + a!.width)
      expect(Math.abs(c!.y - a!.y)).toBeLessThan(2)
      expect(base!.y).toBeGreaterThan(a!.y + a!.height)
      expect(Math.abs(base!.x - a!.x)).toBeLessThan(2)
      expect(Math.abs(p!.x - c!.x)).toBeLessThanOrEqual(4)
      expect(Math.abs(p!.y - base!.y)).toBeLessThan(2)
    } else {
      expect(c!.y).toBeGreaterThan(a!.y + a!.height)
      expect(base!.y).toBeGreaterThan(c!.y + c!.height)
      expect(p!.y).toBeGreaterThan(base!.y + base!.height)
      expect(Math.abs(base!.x - a!.x)).toBeLessThan(2)
      expect(Math.abs(c!.x - a!.x)).toBeLessThanOrEqual(12)
    }
    // Provider action icon is inline in the label row (at/above the input).
    expect(d!.y).toBeLessThan((await provider.boundingBox())!.y)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.screenshot({ path: testInfo.outputPath(`basic-clean-${width}.png`), fullPage: true })
    await form.screenshot({ path: `../.tmp/group-basic-style/card-dark-${width}.png` })

    await provider.fill('javascript:alert(1)')
    await expect(link).toHaveAttribute('href', 'https://provider.example')
    await provider.fill('https://provider.example')
    const toggle = page.getByRole('switch', { name: 'Group enabled' })
    await expect(toggle).toBeChecked()
    await name.fill('Unsaved draft')
    await toggle.click()
    await expect.poll(() => api.requests.length).toBe(1)
    expect(api.requests[0]).toEqual({ enabled: false })
    await expect(toggle).not.toBeChecked()
    await expect(name).toHaveValue('Unsaved draft')
    api.fail()
    api.hold()
    await toggle.click()
    await expect.poll(() => api.requests.length).toBe(2)
    expect(api.requests[1]).toEqual({ enabled: true })
    await expect(toggle).toBeDisabled()
    await expect(toggle).not.toBeChecked()
    api.release()
    await expect(toggle).toBeEnabled()
    await expect(name).toHaveValue('Unsaved draft')
    await expect(page.getByText('Unable to update the Group settings.').first()).toBeVisible()
    const connectionButton = page.getByRole('button', { name: 'Connection settings' })
    await expect(connectionButton).toBeVisible()
    await upstream.fill('https://api.openai.com/v1/v1/')
    await connectionButton.click()
    const connectionDialog = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(connectionDialog).toBeVisible()
    await expect(
      connectionDialog.getByRole('combobox', { name: 'Channel', exact: true }),
    ).toHaveCount(0)
    await expect(connectionDialog.getByRole('textbox', { name: 'Upstream URL' })).toHaveCount(0)
    await expect(form.getByRole('textbox', { name: 'Upstream URL' })).toBeVisible()
    await expect(
      connectionDialog.getByText('https://api.openai.com/v1/models', { exact: false }),
    ).toBeVisible()
    const discoverRequests: unknown[] = []
    await page.route('**/api/models/discover', (route) => {
      discoverRequests.push(route.request().postDataJSON())
      return route.fulfill({
        json: { code: 0, message: 'ok', data: { models: [], upstream: [] } },
      })
    })
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await connectionDialog
      .getByPlaceholder('Temporary key used only for this test; nothing is saved')
      .fill('abandoned-key')
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await connectionDialog.getByRole('button', { name: 'Test address' }).click()
    await expect.poll(() => discoverRequests).toHaveLength(1)
    expect(discoverRequests[0]).toMatchObject({
      group_id: 1,
      connection_test: true,
      credentials_mode: 'saved',
      channel_id: 'openai',
      params: { base_url: 'https://api.openai.com/v1/v1/' },
    })
    expect(discoverRequests[0]).not.toHaveProperty('credentials')
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await connectionDialog
      .getByPlaceholder('Temporary key used only for this test; nothing is saved')
      .fill('temporary-wire-key')
    await connectionDialog.getByRole('button', { name: 'Test address' }).last().click()
    await expect.poll(() => discoverRequests).toHaveLength(2)
    expect(discoverRequests[1]).toMatchObject({
      group_id: 1,
      connection_test: true,
      credentials_mode: 'temporary',
      credentials: 'temporary-wire-key',
      channel_id: 'openai',
    })
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await expect(
      connectionDialog.getByPlaceholder('Temporary key used only for this test; nothing is saved'),
    ).toHaveValue('')
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await connectionDialog.getByRole('button', { name: 'Close' }).click()
    await chooseChannel(page, 'Alternative')
    await connectionButton.click()
    await expect(
      connectionDialog.getByText(
        'The saved key belongs to another channel. Use a temporary key to test.',
      ),
    ).toBeVisible()
    await expect(connectionDialog.getByRole('button', { name: 'Test address' })).toBeDisabled()
    await connectionDialog.getByRole('button', { name: 'Temporary key' }).click()
    await connectionDialog
      .getByPlaceholder('Temporary key used only for this test; nothing is saved')
      .fill('other-channel-key')
    await expect(
      connectionDialog.getByRole('button', { name: 'Test address' }).last(),
    ).toBeEnabled()
    await connectionDialog.getByRole('button', { name: 'Test address' }).last().click()
    await expect.poll(() => discoverRequests).toHaveLength(3)
    expect(discoverRequests[2]).toMatchObject({
      channel_id: 'alternative',
      credentials_mode: 'temporary',
      credentials: 'other-channel-key',
    })
    await connectionDialog.getByRole('button', { name: 'Close' }).click()
    await chooseChannel(page, 'OpenAI')
    await expect(connectionDialog).toHaveCount(0)
    await page.screenshot({ path: testInfo.outputPath(`basic-${width}.png`), fullPage: true })
  })
}

for (const width of [390, 1440]) {
  test(`temporary key panel stays inside connection dialog at ${width}px`, async ({ page }) => {
    test.setTimeout(60000)
    await page.setViewportSize({ width, height: width === 390 ? 844 : 1000 })
    const api = await setup(page)
    await page.goto('/groups/1')
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const dialog = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(dialog).toBeVisible()
    const trigger = dialog.getByRole('button', { name: 'Temporary key' })
    await expect(trigger).toHaveAttribute('aria-expanded', 'false')
    const regionId = await trigger.getAttribute('aria-controls')
    expect(regionId).toBeTruthy()
    const region = dialog.locator(`[id="${regionId}"]`)
    await expect(region).toHaveAttribute('hidden', '')
    await expect(dialog.getByText('Override the saved key for this test')).toHaveCount(0)

    await trigger.press('Enter')
    await expect(trigger).toHaveAttribute('aria-expanded', 'true')
    await expect(region).toBeVisible()
    const help = dialog.getByText(
      'Enter a temporary key to test once. It is never saved. Use a temporary key after changing channels.',
    )
    const input = dialog.getByPlaceholder('Temporary key used only for this test; nothing is saved')
    const testButtons = dialog.getByRole('button', { name: 'Test address' })
    await expect(help).toBeVisible()
    await expect(input).toBeVisible()
    await expect(testButtons).toHaveCount(2)
    await expect(
      dialog.getByRole('heading', { name: 'Override the saved key for this test' }),
    ).toBeVisible()

    const dialogBox = (await dialog.boundingBox())!
    for (const locator of [help, input, testButtons.last()]) {
      const box = (await locator.boundingBox())!
      expect(box.x).toBeGreaterThanOrEqual(dialogBox.x)
      expect(box.y).toBeGreaterThanOrEqual(dialogBox.y)
      expect(box.x + box.width).toBeLessThanOrEqual(dialogBox.x + dialogBox.width)
      expect(box.y + box.height).toBeLessThanOrEqual(dialogBox.y + dialogBox.height)
    }

    await input.fill('temporary-layout-key')
    await expect(input).toHaveValue('temporary-layout-key')

    await trigger.click()
    await expect(trigger).toHaveAttribute('aria-expanded', 'false')
    await expect(region).toHaveAttribute('hidden', '')
    await expect(dialog.getByText('Override the saved key for this test')).toHaveCount(0)
    await expect(
      dialog.getByPlaceholder('Temporary key used only for this test; nothing is saved'),
    ).toHaveCount(0)
    expect(api.requests).toHaveLength(0)
  })
}

test('draft actions appear only when needed and deletion is independent', async ({
  page,
}, testInfo) => {
  await setup(page)
  await page.goto('/groups/1')
  const name = page.locator('#settings-general').getByRole('textbox', { name: 'Name', exact: true })
  await expect(name).toBeVisible()
  await expect(
    page.getByRole('button', { name: 'Connection settings' }).locator('svg'),
  ).toHaveCount(1)
  const bar = page
    .locator('footer')
    .filter({ has: page.getByRole('button', { name: 'Save settings' }) })
  await expect(bar).toHaveCount(0)
  const advanced = page.locator('#group-settings-advanced-target details').filter({
    has: page.getByText('Advanced configuration', { exact: true }),
  })
  await expect(page.getByRole('button', { name: 'Delete Group' })).toBeHidden()
  await advanced.getByText('Advanced configuration', { exact: true }).click()
  const deletion = advanced.getByRole('button', { name: 'Delete Group' })
  await expect(deletion).toBeVisible()
  await advanced.getByText('Advanced configuration', { exact: true }).click()
  await name.fill('Changed group')
  await expect(bar).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('dirty-draft.png'), fullPage: true })
  const inset = await bar.evaluate((element) => {
    const style = getComputedStyle(element)
    return [style.paddingLeft, style.paddingRight]
  })
  expect(inset[0]).toBe(inset[1])
  await expect(bar.getByRole('button', { name: 'Delete Group' })).toHaveCount(0)
  await advanced.getByText('Advanced configuration', { exact: true }).click()
  await expect(deletion).toBeDisabled()
  await bar.getByRole('button', { name: 'Discard' }).click()
  await expect(bar).toHaveCount(0)
  await expect(deletion).toBeEnabled()
  await deletion.click()
  const confirmation = page.getByRole('dialog', { name: /Delete/ })
  await expect(confirmation).toBeVisible()
  await expect(confirmation.getByRole('button', { name: 'Delete Group' })).toBeDisabled()
  await confirmation.getByRole('button', { name: 'Cancel' }).click()
  await name.fill('Saved group')
  await bar.getByRole('button', { name: 'Save settings' }).click()
  await expect(bar).toHaveCount(0)
})
