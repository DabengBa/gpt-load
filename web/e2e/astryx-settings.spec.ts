import { expect, test, type Page, type Route } from '@playwright/test'

// Phase 2 settings-domain coverage for the Astryx entry: section navigation
// with canonical `?section=`, runtime override/restore lifecycle, validation
// gating, header-rule editing, the discard dialog, the global unsaved-change
// interception, and the system-info surface.
//
// The mock mirrors the server contract from `projectSettings`: `data` carries
// `{values, overrides, read_only}` and PUT `/api/settings` accepts
// `{settings: patch}` where null entries restore the built-in default.

interface MockSettingsDto {
  values: Record<string, unknown>
  overrides: string[]
  read_only: string[]
}

function baseSettingsDto(): MockSettingsDto {
  return {
    values: {
      route_strategy: 'native_first',
      first_byte_timeout: 30,
      request_timeout: 600,
      stream_idle_timeout: 60,
      stream_total_timeout: 600,
      retry_count: 2,
      first_provider_attempts: 1,
      blacklist_threshold: 3,
      failover_timeout_seconds: 30,
      retry_budget_percent: 15,
      recovery_duration_seconds: 60,
      blacklist_release_seconds: 30,
      header_rules: { set: {}, remove: [] },
      cors: {
        enabled: false,
        allowed_origins: [],
        allowed_methods: [],
        allowed_headers: [],
        exposed_headers: [],
        allow_credentials: false,
        max_age: 600,
      },
      response_header_rules: { set: {}, remove: [] },
      affinity_enabled: true,
      responses_websocket_enabled: false,
      affinity_ttl: 300,
      affinity_capacity: 100,
      request_log_retention_days: 7,
      models_dev_auto_sync_enabled: true,
      proxy_config: {
        configured_mode: 'inherit',
        effective_mode: 'direct',
        effective_source: 'default',
        has_auth: false,
      },
    },
    overrides: ['request_timeout'],
    read_only: ['models_dev_auto_sync_enabled'],
  }
}

const systemInfoDto = {
  version: '9.9.9-e2e',
  deployment: {
    instance_mode: 'single',
    database: 'sqlite',
    distribution: 'single_binary',
  },
  data_dir: '/srv/gpt-load',
  auth_key: { source: 'environment', path: null },
  encryption: { enabled: true, source: 'key_file', path: '/srv/gpt-load/keys/enc.key' },
}

interface PutCapture {
  patch: Record<string, unknown>
}

// Stateful settings mock: GET returns the current DTO; PUT applies the patch
// (null entries restore defaults → leave overrides) and echoes the result,
// like the real handler.
async function mockSettings(page: Page, dto: MockSettingsDto) {
  const puts: PutCapture[] = []
  const current = structuredClone(dto)
  await page.addInitScript((key) => {
    window.localStorage.setItem('gpt-load.auth-key', key)
  }, 'e2e-auth-key')
  await page.route('**/api/**', async (route: Route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path === '/api/auth/session') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          code: 0,
          message: 'ok',
          data: { authenticated: true, principal_type: 'admin' },
        }),
      })
      return
    }
    if (path === '/api/settings') {
      if (route.request().method() === 'PUT') {
        const body = route.request().postDataJSON() as {
          settings: Record<string, unknown>
        }
        const patch = body.settings
        puts.push({ patch })
        const overrides = new Set(current.overrides)
        for (const [key, value] of Object.entries(patch)) {
          if (value === null) {
            overrides.delete(key)
          } else {
            overrides.add(key)
            current.values[key] = value
          }
        }
        current.overrides = [...overrides]
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data: current }),
      })
      return
    }
    if (path === '/api/system/info') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data: systemInfoDto }),
      })
      return
    }
    if (path === '/api/system/runtime') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          code: 0,
          message: 'ok',
          data: {
            observed_at_ms: 1_700_000_000_000,
            uptime_seconds: 120,
            blocked_access_keys_count: 0,
            gateway: {
              in_flight: 0,
              active_sse: 0,
              active_websocket: 0,
              upstream_calls_total: 0,
              upstream_retries_total: 0,
            },
            access_quota: {
              in_flight: 0,
              reserved_requests: 0,
              reserved_nano_usd: 0,
              concurrency_rejected_total: 0,
              budget_rejected_total: 0,
              overflow_fault_total: 0,
            },
            sqlite: {
              wait_count: 0,
              wait_duration_ms: 0,
              max_open_connections: 4,
              in_use: 0,
            },
            request_log: {
              enqueued_total: 0,
              persisted_total: 0,
              dropped_not_running_total: 0,
              dropped_queue_full_total: 0,
              dropped_stopping_total: 0,
              dropped_persist_failed_total: 0,
              dropped_shutdown_total: 0,
              dropped_total: 0,
              write_failure_total: 0,
              access_quota_checkpoint_write_failure_total: 0,
              access_quota_checkpoint_degraded: false,
              retention_delete_failure_total: 0,
              queue_depth: 0,
              queue_capacity: 100,
              last_write_failure_at_ms: null,
              last_access_quota_checkpoint_write_failure_at_ms: null,
              last_retention_failure_at_ms: null,
            },
            debug_capture: {
              enabled: false,
              running: false,
              retention_seconds: 86400,
              active: 0,
              completed: 0,
              failed: 0,
              sweep_total: 0,
              removed_total: 0,
              sweep_failure_total: 0,
              budget_in_flight_bytes: 0,
              budget_total_bytes: 1024,
              dropped_sessions_total: 0,
              dropped_attempts_total: 0,
              dropped_budget_total: 0,
              dropped_queue_full_total: 0,
              dropped_body_limit_total: 0,
              error: '',
              last_sweep_at_ms: null,
              last_failure_at_ms: null,
            },
          },
        }),
      })
      return
    }
    if (path === '/api/system/update') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data: { update: null } }),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data: {} }),
    })
  })
  return puts
}

async function expectAstryxDocument(page: Page): Promise<void> {
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()
  await expect(page.locator('[data-testid="desktop-nav"]')).toBeVisible()
}

function saveButton(page: Page) {
  return page.getByRole('button', { name: 'Save changes' })
}

test('CORS editor stays readable on wide and narrow screens', async ({ page }, testInfo) => {
  await mockSettings(page, baseSettingsDto())
  await page.setViewportSize({ width: 1920, height: 900 })
  await page.goto('/settings?section=browser-access', { waitUntil: 'load' })
  await page.getByRole('button', { name: 'Override · CORS policy' }).click()
  const form = page
    .locator('#settings-value-cors-origins')
    .locator('xpath=ancestor::div[.//input[@id="settings-value-cors-methods"]][1]')
  const desktop = (await form.boundingBox())!
  expect(desktop.width).toBeLessThanOrEqual(960)
  const methods = (await page.getByLabel('Allowed methods').boundingBox())!
  const headers = (await page.getByLabel('Allowed request headers').boundingBox())!
  expect(headers.x).toBeGreaterThan(methods.x + methods.width - 2)
  await form.screenshot({ path: testInfo.outputPath('cors-desktop.png') })

  await page.setViewportSize({ width: 390, height: 900 })
  const mobileMethods = (await page.getByLabel('Allowed methods').boundingBox())!
  const mobileHeaders = (await page.getByLabel('Allowed request headers').boundingBox())!
  expect(mobileHeaders.y).toBeGreaterThan(mobileMethods.y + mobileMethods.height)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await form.screenshot({ path: testInfo.outputPath('cors-mobile.png') })
})

test('settings task sections use separate responsive surfaces', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/settings', { waitUntil: 'load' })
  const routing = page.locator('#settings-routing')
  const connection = page.locator('#settings-connection')
  const reliability = page.locator('#settings-reliability')
  await expect(routing).toBeVisible()
  for (const section of [
    routing,
    connection,
    reliability,
    page.locator('#settings-browser-access'),
    page.locator('#settings-data-maintenance'),
    page.locator('#settings-system'),
  ]) {
    await expect(section.locator('xpath=ancestor::*[@data-content-panel]')).toHaveCount(1)
    await expect(section.locator('[data-content-panel]')).toHaveCount(0)
  }
  const desktopConnection = (await connection.boundingBox())!
  const desktopReliability = (await reliability.boundingBox())!
  expect(desktopReliability.x).toBeGreaterThan(desktopConnection.x + desktopConnection.width - 2)
  expect(Math.abs(desktopReliability.y - desktopConnection.y)).toBeLessThan(2)
  if (process.env.SETTINGS_SCREENSHOTS) await page.screenshot({ path: '/tmp/settings-desktop.png' })

  await page.setViewportSize({ width: 375, height: 900 })
  const mobileConnection = (await connection.boundingBox())!
  const mobileReliability = (await reliability.boundingBox())!
  expect(mobileReliability.y).toBeGreaterThan(mobileConnection.y + mobileConnection.height)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375)
  if (process.env.SETTINGS_SCREENSHOTS) await page.screenshot({ path: '/tmp/settings-mobile.png' })

  await page.evaluate(() => localStorage.setItem('gpt-load.theme', 'dark'))
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  const panel = routing.locator('xpath=ancestor::*[@data-content-panel]')
  await expect(panel).toHaveCSS('background-color', 'rgb(23, 27, 32)')
  if (process.env.SETTINGS_SCREENSHOTS)
    await page.screenshot({ path: '/tmp/settings-dark-mobile.png' })
})

test('renders all sections and canonicalizes the section route query', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  const nav = page.getByRole('navigation', { name: 'Settings sections' })
  await expect(nav).toBeVisible()
  for (const name of [
    'Routing and scheduling',
    'Connection and timeouts',
    'Retries and credential health',
    'Headers and CORS',
    'Data and maintenance',
    'System information',
  ]) {
    await expect(nav.getByRole('link', { name })).toBeVisible()
    await expect(page.getByRole('heading', { name, exact: true })).toBeVisible()
  }

  // Nav link writes the sparse `?section=` query; the canonical section stays
  // bare `/settings`.
  const maintenance = nav.getByRole('link', { name: 'Data and maintenance' })
  await expect(maintenance).toHaveAttribute('href', '/settings?section=data-maintenance')
  await maintenance.click()
  await expect(page).toHaveURL(/section=data-maintenance/)
  await nav.getByRole('link', { name: 'Routing and scheduling' }).click()
  await expect(page).not.toHaveURL(/section=/)

  // A bogus section deep-link canonicalizes back to bare /settings.
  await page.goto('/settings?section=bogus', { waitUntil: 'load' })
  await expect(page).not.toHaveURL(/section=/)
  await expect(page.getByRole('heading', { name: 'Settings', exact: true })).toBeVisible()
})

test('override → save publishes only the changed keys', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=connection', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  // Baseline: request_timeout is overridden (fixture) — the row shows the
  // override affordance; stream_idle_timeout shows "Override".
  await page.getByRole('button', { name: 'Override · Stream idle timeout' }).click()
  const input = page.getByLabel('Value for Stream idle timeout')
  await input.fill('90')
  await expect(page.getByText('1 unsaved runtime settings')).toBeVisible()

  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  expect(puts).toHaveLength(1)
  expect(puts[0].patch).toEqual({ stream_idle_timeout: 90 })
})

test('request log retention days reflects saved values without a refresh', async ({ page }) => {
  const dto = baseSettingsDto()
  dto.overrides.push('request_log_retention_days')
  const puts = await mockSettings(page, dto)
  await page.goto('/settings?section=data-maintenance', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  const retention = page.getByLabel('Value for Request-log retention days')
  await expect(retention).toHaveValue('7')

  await retention.fill('9')
  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  await expect(retention).toHaveValue('9')
  expect(puts.at(-1)?.patch).toEqual({ request_log_retention_days: 9 })

  await retention.fill('10')
  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  await expect(retention).toHaveValue('10')
  expect(puts.at(-1)?.patch).toEqual({ request_log_retention_days: 10 })
})

test('restore default sends a null patch entry', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=connection', { waitUntil: 'load' })

  await page.getByRole('button', { name: 'Restore default · Total request timeout' }).click()
  await expect(page.getByText('Pending restore')).toBeVisible()

  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  expect(puts.at(-1)?.patch).toEqual({ request_timeout: null })
})

test('invalid intermediate input blocks save with a validation summary', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=connection', { waitUntil: 'load' })

  await page.getByRole('button', { name: 'Override · Stream idle timeout' }).click()
  const input = page.getByLabel('Value for Stream idle timeout')
  await input.fill('0')

  await expect(page.getByText('Fix these settings before saving:')).toBeVisible()
  // Do not rely on the pointer remaining over the error icon after editing.
  await page.mouse.move(0, 0)
  await page.getByRole('button', { name: 'Error details' }).hover()
  await expect(
    page
      .getByTestId('astryx-shell')
      .getByText('Enter a positive safe integer no greater than 9,223,372,036.'),
  ).toBeVisible()
  await expect(saveButton(page)).toBeDisabled()

  // Correcting the value re-enables save.
  await input.fill('45')
  await expect(saveButton(page)).toBeEnabled()
})

test('read-only settings are locked and cannot enter the draft', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=reliability', { waitUntil: 'load' })

  const lockedRow = page
    .locator('div')
    .filter({ hasText: 'Automatically sync the Models.dev catalog' })
    .last()
  await expect(page.getByText('Locked by environment')).toBeVisible()
  await expect(lockedRow.getByRole('button', { name: /Override/ })).toHaveCount(0)

  // Editing a normal field and saving must not include the locked key.
  await page.getByRole('button', { name: 'Override · Maximum attempts' }).click()
  await page.getByLabel('Value for Maximum attempts').fill('4')
  await saveButton(page).click()
  expect(puts.at(-1)?.patch).toEqual({ retry_count: 4 })
})

test('discard dialog restores the published baseline', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=connection', { waitUntil: 'load' })

  await page.getByRole('button', { name: 'Override · Stream idle timeout' }).click()
  const input = page.getByLabel('Value for Stream idle timeout')
  await input.fill('90')
  await expect(page.getByText('1 unsaved runtime settings')).toBeVisible()

  await page.getByRole('button', { name: 'Discard', exact: true }).click()
  const dialog = page.getByRole('dialog', {
    name: 'Discard all unsaved changes?',
  })
  await expect(dialog).toBeVisible()
  await dialog.getByRole('button', { name: 'Discard changes' }).click()

  // Baseline restored: dirty badge gone and the override button is back.
  await expect(page.getByText('unsaved runtime settings')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Override · Stream idle timeout' })).toBeVisible()
})

test('unsaved-change interception blocks leaving the page', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=connection', { waitUntil: 'load' })

  await page.getByRole('button', { name: 'Override · Stream idle timeout' }).click()
  await page.getByLabel('Value for Stream idle timeout').fill('90')

  await page.locator('[data-testid="desktop-nav"]').getByRole('link', { name: 'Groups' }).click()
  const dialog = page.getByRole('alertdialog', {
    name: 'Discard unsaved changes?',
  })
  await expect(dialog).toBeVisible()

  // Continue editing stays on /settings with the draft intact.
  await dialog.getByRole('button', { name: 'Continue editing' }).click()
  await expect(page).toHaveURL(/settings/)
  await expect(page.getByLabel('Value for Stream idle timeout')).toHaveValue('90')

  // Confirming discards and navigates away.
  await page.locator('[data-testid="desktop-nav"]').getByRole('link', { name: 'Groups' }).click()
  await page
    .getByRole('alertdialog', { name: 'Discard unsaved changes?' })
    .getByRole('button', { name: 'Discard changes' })
    .click()
  await expect(page).toHaveURL(/\/groups/)
})

test('header-rule rows edit, validate, and publish to the save patch', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=browser-access', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  // The upstream-rules block shows the effective summary until overridden.
  // (leaf articles only — the page-level article matches descendant text too)
  const block = page
    .getByRole('article')
    .filter({ hasText: 'Upstream request header rules' })
    .filter({ hasNot: page.getByRole('article') })
  await expect(block.getByText('0 rules')).toBeVisible()

  await page.getByRole('button', { name: 'Override · Upstream request header rules' }).click()
  const editor = block.getByRole('region', { name: 'Header rules' })

  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').first().fill('X-Trace-Id')
  await editor.getByLabel('Header value').first().fill('abc-123')
  await expect(block.getByText('1 rules')).toBeVisible()

  // Duplicate names fail validation case-insensitively and block save.
  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').nth(1).fill('x-trace-id')
  // Astryx links its generated tooltip description to each invalid field.
  await expect(editor.getByLabel('Header name').nth(1)).toHaveAccessibleDescription(
    'Duplicate header names are not allowed (case-insensitive).',
  )
  await expect(page.getByText('Fix these settings before saving:')).toBeVisible()
  await expect(saveButton(page)).toBeDisabled()

  await editor.getByRole('button', { name: 'Delete rule' }).nth(1).click()
  await expect(saveButton(page)).toBeEnabled()

  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  expect(puts.at(-1)?.patch).toMatchObject({
    header_rules: { set: { 'X-Trace-Id': 'abc-123' }, default: {}, remove: [] },
  })
})

test('default header rule edits save, echo, and persist the fallback value', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=browser-access', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  const block = page
    .getByRole('article')
    .filter({ hasText: 'Upstream request header rules' })
    .filter({ hasNot: page.getByRole('article') })

  await page.getByRole('button', { name: 'Override · Upstream request header rules' }).click()
  const editor = block.getByRole('region', { name: 'Header rules' })
  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').first().fill('User-Agent')
  await editor.getByRole('button', { name: 'Default', exact: true }).click()
  await editor.getByLabel('Header value').first().fill('gpt-load-browser/1.0')
  await expect(block.getByText('1 rules')).toBeVisible()
  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()

  expect(puts.at(-1)?.patch).toMatchObject({
    header_rules: { set: {}, default: { 'User-Agent': 'gpt-load-browser/1.0' }, remove: [] },
  })
  await expect(editor.getByLabel('Header name').first()).toHaveValue('User-Agent')
  await expect(editor.getByLabel('Header value').first()).toHaveValue('gpt-load-browser/1.0')

  await page.reload({ waitUntil: 'load' })
  const reloadedBlock = page
    .getByRole('article')
    .filter({ hasText: 'Upstream request header rules' })
    .filter({ hasNot: page.getByRole('article') })
  await expect(reloadedBlock.getByLabel('Header name').first()).toHaveValue('User-Agent')
  await expect(reloadedBlock.getByLabel('Header value').first()).toHaveValue('gpt-load-browser/1.0')
})

test('response rule saves without request-only defaults', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=browser-access')
  await page.getByRole('button', { name: 'Override · Downstream response header rules' }).click()
  const editor = page.getByRole('region', { name: 'Header rules' }).last()
  await editor.getByRole('button', { name: 'Add rule' }).click()
  await expect(editor.getByRole('button', { name: 'Default', exact: true })).toHaveCount(0)
  await editor.getByLabel('Header name').first().fill('X-Test')
  await editor.getByLabel('Header value').first().fill('ok')
  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  expect(puts.at(-1)?.patch.response_header_rules).toEqual({ set: { 'X-Test': 'ok' }, remove: [] })
})

test('invalid saved response headers block unrelated edits until corrected', async ({ page }) => {
  const settings = baseSettingsDto()
  settings.overrides.push('response_header_rules')
  settings.values.response_header_rules = { set: { Cookie: 'example' }, default: {}, remove: [] }
  await mockSettings(page, settings)
  await page.goto('/settings?section=browser-access', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  const name = page.getByLabel('Header name', { exact: true })
  await expect(name).toHaveValue('Cookie')
  await page.getByRole('button', { name: 'Override · Stream idle timeout' }).click()
  await expect(saveButton(page)).toBeDisabled()
  await name.fill('X-Example')
  await expect(saveButton(page)).toBeEnabled()
})

test('CORS enablement round-trips through the save patch', async ({ page }) => {
  const puts = await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=browser-access', { waitUntil: 'load' })

  // CORS edits require the override like every other runtime setting.
  await page.getByRole('button', { name: 'Override · CORS policy' }).click()
  await page.getByRole('switch', { name: 'Enable CORS' }).click()
  await page.getByLabel('Allowed origins').fill('https://app.example')
  await page.getByLabel('Allowed methods').fill('GET, POST')
  // Enabled CORS requires a non-empty allowed-headers list.
  await page.getByLabel('Allowed request headers').fill('Content-Type, Authorization')

  await saveButton(page).click()
  await expect(page.getByText('Settings saved at')).toBeVisible()
  const cors = puts.at(-1)?.patch.cors as Record<string, unknown>
  expect(cors).toMatchObject({
    enabled: true,
    allowed_origins: ['https://app.example'],
    allowed_methods: ['GET', 'POST'],
  })
})

test('system section renders deployment facts and the latest-version state', async ({ page }) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings?section=system', { waitUntil: 'load' })

  await expect(page.getByText('9.9.9-e2e')).toBeVisible()
  await expect(page.getByText('SQLite', { exact: true })).toBeVisible()
  await expect(page.getByText('/srv/gpt-load', { exact: true })).toBeVisible()
  // Update checks are manual — the button drives a force=true fetch.
  await page.getByRole('button', { name: 'Check for updates' }).click()
  await expect(page.getByText('You are already on the latest version')).toBeVisible()

  // Credentials and system information both legitimately render secret-source
  // badges. Scope these assertions to the system section's deployment facts.
  const systemSection = page.locator('#settings-system')
  await expect(systemSection.getByText('Environment variable', { exact: true })).toBeVisible()
  await expect(systemSection.getByText('Key file', { exact: true })).toBeVisible()
  await expect(systemSection.getByRole('button', { name: 'Copy path' })).toBeVisible()
})

test('settings populated content stays within responsive page bounds', async ({
  page,
}, testInfo) => {
  await mockSettings(page, baseSettingsDto())
  await page.goto('/settings')
  await expect(saveButton(page)).toBeVisible({
    timeout: 30_000,
  })
  for (const width of [390, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    await expect(saveButton(page)).toBeVisible()
    expect(
      await page.evaluate(() =>
        Math.max(document.documentElement.scrollWidth, document.body.scrollWidth),
      ),
    ).toBeLessThanOrEqual(width)
    await page.screenshot({
      path: testInfo.outputPath('settings-' + width + '.png'),
      fullPage: true,
    })
  }
})
