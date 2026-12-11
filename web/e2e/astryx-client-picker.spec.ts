import { expect, test, type Locator, type Page, type Route } from '@playwright/test'

const allProtocols = [
  'openai-completions',
  'openai-responses',
  'openai-images',
  'openai-embeddings',
  'rerank',
  'anthropic',
  'gemini',
]

const prodKey = {
  id: 1,
  name: 'prod-key',
  masked_key: 'sk-p•••xyz',
  protocols: allProtocols,
}
const devKey = {
  id: 2,
  name: 'dev-key',
  masked_key: 'sk-d•••abc',
  protocols: ['openai-completions'],
}

function homePayload(nowMS: number) {
  return {
    server_now_ms: nowMS,
    started_at_ms: nowMS - 7_200_000,
    version: 'v1.2.3',
    inventory: {
      group_count: 2,
      credential_count: 5,
      available_credential_count: 4,
      model_count: 3,
    },
    access_keys: [prodKey, devKey],
    current_access_key: null,
  }
}

function statisticsPayload(nowMS: number) {
  const bucketMS = 86_400_000
  const bucketCount = 30
  const toMS = (Math.floor(nowMS / bucketMS) + 1) * bucketMS
  const fromMS = toMS - bucketMS * bucketCount
  return {
    range: '30d',
    granularity: 'day',
    from_ms: fromMS,
    to_ms: toMS,
    observed_at_ms: nowMS,
    summary: {
      request_count: 0,
      success_count: 0,
      failure_count: 0,
      total_tokens: 0,
      input_tokens: 0,
      cache_read_tokens: 0,
      cache_write_unknown_tokens: 0,
      estimated_cost_nano_usd: '0',
      usage_missing_count: 0,
      partial_count: 0,
      unpriced_request_count: 0,
      pricing_partial_count: 0,
    },
    series: [],
    rankings: { models: [], groups: [], access_keys: [] },
  }
}

async function mockHome(page: Page): Promise<void> {
  await page.addInitScript(() => {
    window.localStorage.setItem('gpt-load.auth-key', 'e2e-auth-key')
  })
  await page.route('**/api/**', async (route: Route) => {
    const path = new URL(route.request().url()).pathname
    const nowMS = Date.now()
    const fulfill = (data: unknown) =>
      route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data }),
      })
    if (path === '/api/auth/session') {
      await fulfill({ authenticated: true, principal_type: 'admin' })
    } else if (path === '/api/home') {
      await fulfill(homePayload(nowMS))
    } else if (path === '/api/home/statistics') {
      await fulfill(statisticsPayload(nowMS))
    } else if (path === '/api/health') {
      await fulfill({
        observed_at_ms: nowMS,
        version: 'v1.2.3',
        uptime_seconds: 7200,
        snapshot_revision: 1,
        stats_window_seconds: 300,
        counts: { credentials: 5, available: 4, cooldown: 0, blacklisted: 0 },
        groups: [],
        cooldown_credentials: [],
        blacklisted_credentials: [],
        blocked_access_keys: [],
        request_log: {},
        debug_capture: {},
      })
    } else if (path === '/api/system/update') {
      await fulfill({ update: null })
    } else {
      await fulfill({})
    }
  })
}

async function openPicker(page: Page) {
  const trigger = page.getByRole('button', { name: /Select a client/ })
  await trigger.click()
  return {
    trigger,
    search: page.getByRole('combobox', { name: 'Search options' }),
    listbox: page.getByRole('listbox', { name: 'Select a client' }),
  }
}

async function activeOption(page: Page, search: Locator): Promise<Locator> {
  const activeID = await search.getAttribute('aria-activedescendant')
  expect(activeID, 'combobox must expose an active descendant after arrow navigation').toBeTruthy()
  return page.locator(`[id="${activeID}"]`)
}

test('client picker exposes grouped searchable combobox semantics and keyboard selection', async ({
  page,
}) => {
  await mockHome(page)
  await page.goto('/', { waitUntil: 'load' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()

  const { search, listbox } = await openPicker(page)
  await expect(search).toBeVisible()
  await expect(search).toBeFocused()
  await expect(search).toHaveAttribute('aria-expanded', 'true')
  await expect(search).toHaveAttribute(
    'aria-controls',
    (await listbox.getAttribute('id')) as string,
  )
  await expect(listbox).toBeVisible()

  await expect(page.getByRole('group', { name: 'Command line' })).toBeVisible()
  await expect(page.getByRole('group', { name: 'Desktop apps' })).toBeVisible()
  await expect(page.getByRole('group', { name: 'Web and extensions' })).toBeVisible()
  const codex = listbox.getByRole('option', { name: /Codex/ })
  await expect(codex).toBeVisible()
  await expect(codex.locator('.channel-icon')).toHaveCount(1)

  await search.fill('CLI')
  await expect(listbox.getByRole('option', { name: /Codex/ })).toBeVisible()
  await expect(listbox.getByRole('option', { name: /Gemini CLI/ })).toBeVisible()
  await expect(listbox.getByRole('option', { name: /Claude Code/ })).toBeVisible()
  await expect(listbox.getByRole('option', { name: /CC Switch/ })).toHaveCount(0)
  await expect(search).not.toHaveAttribute('aria-activedescendant', /.+/)
  await search.press('ArrowDown')
  const first = await activeOption(page, search)
  await expect(first).toHaveAttribute('role', 'option')
  await expect(first).toContainText('Codex')
  await search.press('ArrowDown')
  await expect(await activeOption(page, search)).not.toHaveAttribute(
    'id',
    (await first.getAttribute('id')) as string,
  )
  await search.press('ArrowUp')
  await expect(await activeOption(page, search)).toHaveAttribute(
    'id',
    (await first.getAttribute('id')) as string,
  )
  await search.press('Enter')
  await expect(search).toHaveCount(0)
  await expect(page).toHaveURL(/[?&]client=codex/)
})

test('client picker Escape closes without choosing and returns focus to the trigger', async ({
  page,
}) => {
  await mockHome(page)
  await page.goto('/', { waitUntil: 'load' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()

  const { trigger, search, listbox } = await openPicker(page)
  await search.press('ArrowDown')
  await expect(await activeOption(page, search)).toBeVisible()
  await search.press('Escape')
  await expect(search).toHaveCount(0)
  await expect(listbox).toHaveCount(0)
  await expect(page).not.toHaveURL(/[?&]client=/)
  await expect
    .poll(() => trigger.evaluate((element) => element === document.activeElement))
    .toBe(true)
})

test('selecting a protocol-incompatible client explains why it cannot use the key', async ({
  page,
}) => {
  await mockHome(page)
  await page.goto('/', { waitUntil: 'load' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()
  await page.getByRole('combobox', { name: 'Access key' }).click()
  await page.getByRole('option', { name: /dev-key/ }).click()
  await expect(page).toHaveURL(/access_key_id=2/)

  const { search, listbox } = await openPicker(page)
  await expect(page.getByRole('group', { name: 'Not available for this key' })).toBeVisible()
  const codex = listbox.getByRole('option', { name: /Codex/ })
  await expect(codex).toBeVisible()

  await search.fill('codex')
  await expect(codex).toBeVisible()
  await search.press('ArrowDown')
  await expect(search).toHaveAttribute('aria-activedescendant', (await codex.getAttribute('id'))!)
  await search.press('Enter')
  await expect(page).toHaveURL(/[?&]client=codex/)
  await expect(page.getByText(/Codex requires .* for this access key/)).toBeVisible()
})
