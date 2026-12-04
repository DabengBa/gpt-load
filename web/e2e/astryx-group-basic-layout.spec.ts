import { expect, test } from '@playwright/test'

import { mockGroupModels } from './fixtures/group-models-mock'

test('channel loading failure preserves current value and can be retried', async ({ page }) => {
  await setup(page)
  let calls = 0
  await page.route('**/api/channels**', (route) => {
    calls += 1
    if (calls === 1) return route.fulfill({ status: 500, json: { code: 500, message: 'failed' } })
    return route.fallback()
  })
  await page.goto('/groups/1')
  await page.getByRole('button', { name: 'Connection settings' }).click()
  const form = page.getByRole('dialog', { name: 'Connection settings' })
  const channel = form.getByRole('combobox', { name: 'Channel', exact: true })
  await expect(form.getByRole('alert')).toContainText('Unable to load channels')
  await expect(channel).toHaveValue('openai')
  await expect(channel).toBeDisabled()
  await form.getByRole('button', { name: 'Retry' }).click()
  await expect(channel).toBeEnabled()
  await expect(channel.locator('option:checked')).toHaveText('OpenAI')
  await expect(form.getByRole('alert')).toHaveCount(0)
})

async function setup(page: import('@playwright/test').Page) {
  await mockGroupModels(page)
  const runtime = {
    first_byte_timeout: 30,
    request_timeout: 60,
    stream_idle_timeout: 30,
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
                  required: true,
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
    const api = await setup(page)
    await page.goto('/groups/1')
    const form = page.locator('#settings-general')
    const name = form.getByRole('textbox', { name: 'Name', exact: true })
    const siteDetails = page.getByText('Site access details')
    await siteDetails.click()
    const provider = siteDetails
      .locator('xpath=../..')
      .getByRole('textbox', { name: 'Provider website' })
    const userId = siteDetails.locator('xpath=../..').getByRole('textbox', { name: 'User ID' })
    const token = siteDetails.locator('xpath=../..').getByLabel('Access token')
    await expect(provider).toBeVisible({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const dialog = page.getByRole('dialog', { name: 'Connection settings' })
    const channel = dialog.getByRole('combobox', { name: 'Channel', exact: true })
    const upstream = dialog.getByRole('textbox', { name: 'Upstream URL' })
    await expect(channel).toHaveValue('openai')

    await page.context().grantPermissions(['clipboard-read', 'clipboard-write'])
    await upstream.fill('https://draft.example/v1')
    await upstream.selectText()
    await upstream.press('Control+C')
    await expect
      .poll(() => page.evaluate(() => navigator.clipboard.readText()))
      .toBe('https://draft.example/v1')
    await upstream.fill('https://upstream.example/v1')
    await channel.selectOption('alternative')
    await expect(dialog.getByRole('textbox', { name: 'Tenant' })).toBeVisible()
    await channel.selectOption('openai')
    await dialog.getByRole('button', { name: 'Close' }).click()
    await expect(userId).toBeVisible()
    await expect(token).toHaveAttribute('type', 'password')
    await expect(page.getByRole('heading', { name: 'Site access' })).toHaveCount(0)
    const link = form.getByRole('link', {
      name: 'Open provider website https://provider.example in a new tab',
    })
    await expect(link).toHaveAttribute('href', 'https://provider.example')
    await expect(link).toHaveAttribute('target', '_blank')
    await expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    await expect(link).toHaveAttribute('title', /in a new tab/)
    await expect(provider).toHaveAccessibleDescription(/does not change where requests are sent/)
    await expect(
      page
        .locator('header')
        .filter({ has: page.locator('#group-detail-title') })
        .getByRole('link', { name: /Open provider website/ }),
    ).toHaveCount(0)
    const [a, c, d, f, g] = await Promise.all([
      name.boundingBox(),
      provider.boundingBox(),
      link.boundingBox(),
      userId.boundingBox(),
      token.boundingBox(),
    ])
    expect(a).not.toBeNull()
    expect(c!.y).toBeLessThan(f!.y)
    expect(f!.y).toBeLessThan(g!.y)
    expect(d!.y).toBeGreaterThanOrEqual(c!.y)
    expect(d!.y).toBeLessThan(f!.y)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.screenshot({ path: testInfo.outputPath(`basic-clean-${width}.png`), fullPage: true })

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
    await connectionButton.click()
    const connectionDialog = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(connectionDialog).toBeVisible()
    await expect(
      connectionDialog.getByRole('combobox', { name: 'Channel', exact: true }),
    ).toBeVisible()
    const upstreamURL = connectionDialog.getByRole('textbox', { name: 'Upstream URL' })
    await upstreamURL.fill('https://api.openai.com/v1/v1/')
    await expect(
      connectionDialog.getByText('https://api.openai.com/v1/models', { exact: false }),
    ).toBeVisible()
    await expect(connectionDialog.getByText('Version path may differ; please verify')).toHaveCount(
      0,
    )
    await expect(connectionDialog.getByRole('button', { name: 'Test address' })).toBeVisible()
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
    await connectionDialog
      .getByRole('combobox', { name: 'Channel', exact: true })
      .selectOption('alternative')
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
    await expect(form.getByRole('combobox', { name: 'Channel', exact: true })).toHaveCount(0)
    await connectionDialog.getByRole('button', { name: 'Close' }).click()
    await expect(connectionDialog).toHaveCount(0)
    await expect(form.getByRole('combobox', { name: 'Channel', exact: true })).toHaveCount(0)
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
    await expect(dialog.getByText('Override the saved key for this test')).toHaveCount(0)

    await trigger.click()
    await expect(trigger).toHaveAttribute('aria-expanded', 'true')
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
    await expect(dialog.getByText('Override the saved key for this test')).toHaveCount(0)
    await expect(
      dialog.getByPlaceholder('Temporary key used only for this test; nothing is saved'),
    ).toHaveCount(0)
    expect(api.requests).toHaveLength(0)
  })
}
