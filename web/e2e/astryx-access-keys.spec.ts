import { expect, test, type Page, type Route } from '@playwright/test'

// Access-key + agent-credential coverage on the Astryx entry. The standalone
// /access-keys page now redirects into Settings → credentials
// (/settings?section=credentials), which hosts the collection, the create/edit
// drawer (unsaved guard), row actions (status toggle, delete with typed
// confirmation, cost-limit reset), the rotate flow, reveal-on-copy, and the
// agent-credential list/create/disable surfaces.
//
// The mock mirrors `projectAccessKeyCollection` invariants: summary totals
// must equal active+disabled, pagination must match total_pages derivation,
// and no collection field may look secret-like (masked_key only). Agent
// credentials follow the same rule — `secret` only exists on a fresh create.

const now = 1730000000000
const credentialsPath = '/settings?section=credentials'

async function accessKeyFilterBounds(page: Page) {
  const filters = page.getByRole('group', { name: 'Filter access keys' })
  return filters.evaluate((filterGroup) => {
    // The accessible input/button are inset inside their visible bordered controls.
    const search = filterGroup.querySelector('.astryx-text-input')
    const status = filterGroup.parentElement?.querySelector('.astryx-selector')
    if (!search || !status) throw new Error('Access key filter controls not found')

    // Read both rectangles in one frame: settings navigation can scroll the page.
    const searchRect = search.getBoundingClientRect()
    const statusRect = status.getBoundingClientRect()
    return {
      search: {
        x: searchRect.x,
        y: searchRect.y,
        width: searchRect.width,
        height: searchRect.height,
      },
      status: {
        x: statusRect.x,
        y: statusRect.y,
        width: statusRect.width,
        height: statusRect.height,
      },
    }
  })
}

function accessKey(
  id: number,
  name: string,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    id,
    name,
    masked_key: `sk-00000000****${String(id).padStart(4, '0')}`,
    status: 'active',
    filters: { groups: [], protocols: [], models: [], allowed_cidrs: [] },
    expires_at_ms: null,
    rpm_limit: 0,

    cost_limit_rules: [],
    created_at_ms: now - 86_400_000,
    updated_at_ms: now - 3_600_000,
    expired: false,
    last_request_at_ms: now - 60_000,
    ...overrides,
  }
}

const prodGroupOption = {
  id: 1,
  name: 'prod',
  channel_id: 'openai',
  params: {},
  provider_url: null,
  enabled: true,
  models: ['gpt-4o'],
}

const openaiChannel = {
  channel_id: 'openai',
  name: 'OpenAI',
  mark: 'O',
  icon: 'openai',
  search_terms: [],
  description: '',
  default_base_url: 'https://api.openai.com',

  param_fields: [],
  credential_fields: [],
  connection: { credential_input: 'batch_text' },
  capabilities: {
    model_discovery: false,

    outbound_proxy: false,
  },
  routes: [
    {
      client_protocol: 'openai-completions',
      operation: 'chat_completion',
      route_mode: 'native',
      model_dependent: false,
      possible_modes: [],
    },
  ],
  client_protocols: ['openai-completions'],
}

// Mutation responses project only AccessKeyMetadata — collection-item fields
// (`expired`, `last_request_at_ms`) are rejected by the strict projector, so
// the mock strips them before fulfilling POST/PUT/rotate.
function metadataOnly(item: Record<string, unknown>): Record<string, unknown> {
  const rest = { ...item }
  delete rest.expired
  delete rest.last_request_at_ms
  return rest
}

interface AccessKeysRequests {
  collectionQueries: URLSearchParams[]
  posts: Record<string, unknown>[]
  puts: { id: number; body: Record<string, unknown> }[]
  deletes: number[]
  reveals: number[]
  rotates: number[]
  resets: { id: number; body: Record<string, unknown> }[]
  agentCredentialPosts: Record<string, unknown>[]
  agentCredentialDisables: number[]
}

async function mockAccessKeys(
  page: Page,
  options: {
    principalType?: 'admin' | 'access_key'
    empty?: boolean
    quota?: boolean
    reservedQuota?: boolean
    groups?: Record<string, unknown>[]
    channelsError?: boolean
  } = {},
): Promise<AccessKeysRequests> {
  const principalType = options.principalType ?? 'admin'
  const requests: AccessKeysRequests = {
    collectionQueries: [],
    posts: [],
    puts: [],
    deletes: [],
    reveals: [],
    rotates: [],
    resets: [],
    agentCredentialPosts: [],
    agentCredentialDisables: [],
  }
  const total = { id: 11, kind: 'total', limit_usd: '10.0', period_seconds: 0 }
  let items: Record<string, unknown>[] = options.empty
    ? []
    : [
        accessKey(
          1,
          'prod key',
          options.quota || options.reservedQuota
            ? {
                cost_limit_rules: [total],
                cost_limit_status: {
                  observed_at_ms: now,
                  allowed: true,
                  recoverable: false,
                  next_available_at_ms: null,
                  rules: [
                    {
                      ...total,
                      used_usd: '2',
                      reserved_usd: options.reservedQuota ? '3' : '0',
                      remaining_usd: options.reservedQuota ? '5' : '8',
                      status: 'available',
                      window_started_at_ms: null,
                      window_ends_at_ms: null,
                    },
                  ],
                },
              }
            : {},
        ),
        accessKey(2, 'dev key', {
          status: 'disabled',
          rpm_limit: 600,
          cost_limit_rules: [
            total,
            { id: 12, kind: 'periodic', limit_usd: '1.5', period_seconds: 86_400 },
          ],
        }),
      ]
  let nextID = 3
  let agentCredentials: Record<string, unknown>[] = []
  let nextAgentID = 1

  await page.addInitScript((key) => {
    window.localStorage.setItem('gpt-load.auth-key', key)
  }, 'e2e-auth-key')

  await page.route('**/api/**', async (route: Route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname
    const fulfill = (data: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data }),
      })

    if (path === '/api/auth/session') {
      await fulfill({ authenticated: true, principal_type: principalType })
      return
    }
    if (path === '/api/access-keys' && request.method() === 'GET') {
      requests.collectionQueries.push(url.searchParams)
      const page_ = Number(url.searchParams.get('page') ?? '1')
      const totalItems = items.length
      const totalPages = totalItems === 0 ? 0 : Math.ceil(totalItems / 20)
      await fulfill({
        summary: {
          total: totalItems,
          active: items.filter((item) => item.status === 'active').length,
          disabled: items.filter((item) => item.status === 'disabled').length,
        },
        items: items.slice((page_ - 1) * 20, page_ * 20),
        pagination: {
          page: page_,
          page_size: 20,
          total_items: totalItems,
          total_pages: totalPages,
        },
      })
      return
    }
    if (path === '/api/access-keys' && request.method() === 'POST') {
      const body = request.postDataJSON() as Record<string, unknown>
      requests.posts.push(body)
      const created = accessKey(nextID++, typeof body.name === 'string' ? body.name : 'unnamed', {
        filters: body.filters ?? { groups: [], protocols: [], models: [], allowed_cidrs: [] },
        rpm_limit: body.rpm_limit ?? 0,
      })
      items = [created, ...items]
      await fulfill({
        ...metadataOnly(created),
        key: `sk-e2e-new-${String(created.id)}`,
        replayed: false,
      })
      return
    }
    const itemMatch = /^\/api\/access-keys\/(\d+)(?:\/(reveal|rotate|cost-limits\/reset))?$/.exec(
      path,
    )
    if (itemMatch) {
      const id = Number(itemMatch[1])
      const action = itemMatch[2]
      const target = items.find((item) => item.id === id)
      if (action === 'reveal') {
        requests.reveals.push(id)
        await fulfill({ id, key: `sk-e2e-revealed-${id}`, revealed_at_ms: now })
        return
      }
      if (action === 'rotate' && request.method() === 'POST') {
        requests.rotates.push(id)
        if (target) Object.assign(target, { updated_at_ms: now })
        await fulfill({
          ...(target ? metadataOnly(target) : {}),
          key: `sk-e2e-rotated-${id}`,
          replayed: false,
          updated_at_ms: now,
        })
        return
      }
      if (action === 'cost-limits/reset' && request.method() === 'POST') {
        requests.resets.push({ id, body: request.postDataJSON() as Record<string, unknown> })
        await fulfill({ reset: true })
        return
      }
      if (request.method() === 'PUT' && target) {
        const body = request.postDataJSON() as Record<string, unknown>
        requests.puts.push({ id, body })
        Object.assign(target, body, { updated_at_ms: now })
        await fulfill(metadataOnly(target))
        return
      }
      if (request.method() === 'DELETE' && target) {
        requests.deletes.push(id)
        items = items.filter((item) => item.id !== id)
        await fulfill({ deleted: true })
        return
      }
      await fulfill(target ? metadataOnly(target) : {}, target ? 200 : 404)
      return
    }
    if (path === '/api/agent-credentials' && request.method() === 'GET') {
      await fulfill({ items: agentCredentials })
      return
    }
    if (path === '/api/agent-credentials' && request.method() === 'POST') {
      const body = request.postDataJSON() as Record<string, unknown>
      requests.agentCredentialPosts.push(body)
      const created = {
        id: nextAgentID++,
        name: typeof body.name === 'string' ? body.name : 'agent',
        scopes: body.scopes ?? ['diagnostics:read'],
        status: 'active',
        expires_at_ms: body.expires_at_ms ?? null,
        disabled_at_ms: null,
        created_at_ms: now,
        updated_at_ms: now,
      }
      agentCredentials = [created, ...agentCredentials]
      await fulfill({
        ...created,
        secret: `gla_e2e_secret_${created.id}`,
        replayed: false,
        operation_id: `op-${created.id}`,
      })
      return
    }
    const agentMatch = /^\/api\/agent-credentials\/(\d+)\/disable$/.exec(path)
    if (agentMatch && request.method() === 'POST') {
      const id = Number(agentMatch[1])
      requests.agentCredentialDisables.push(id)
      const target = agentCredentials.find((item) => item.id === id)
      if (target) {
        target.status = 'disabled'
        target.disabled_at_ms = now
        target.updated_at_ms = now
      }
      await fulfill(target ?? {})
      return
    }
    if (path === '/api/system/info') {
      await fulfill({
        version: 'e2e',
        deployment: { instance_mode: 'single', database: 'sqlite', distribution: 'single_binary' },
        data_dir: '/data',
        auth_key: { source: 'environment', path: null },
        encryption: { enabled: true, source: 'key_file', path: '/data/encryption.key' },
      })
      return
    }
    if (path === '/api/groups/options') {
      await fulfill(options.groups ?? [prodGroupOption])
      return
    }
    if (path === '/api/channels') {
      if (options.channelsError) {
        await route.fulfill({ status: 500, contentType: 'application/json', body: '{}' })
        return
      }
      await fulfill({ items: [openaiChannel], total: 1 })
      return
    }
    await fulfill({})
  })
  return requests
}

test.setTimeout(90_000)

async function expectAstryxDocument(page: Page): Promise<void> {
  // The first astryx navigation in a run eats the cold vite transform of the
  // whole module graph; give the shell assertion room while `goto` uses
  // `commit` so the response itself never blocks on it.
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({
    timeout: 60_000,
  })
  await expect(page.locator('[data-testid="desktop-nav"]')).toBeVisible()
}

async function openEditDrawer(page: Page, name: string) {
  await page.getByRole('button', { name: `Open details for access key “${name}”` }).click()
  const dialog = page.getByRole('dialog', { name: 'Edit access key' })
  await expect(dialog).toBeVisible()
  return dialog
}

test('credential tasks have distinct surfaces and mobile filters remain usable', async ({
  page,
}) => {
  await mockAccessKeys(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  const section = page.locator('#settings-credentials')
  const admin = page.getByRole('heading', { name: 'Administrator sign-in key' })
  const keys = page.getByRole('heading', { name: 'Client access keys', exact: true })
  const agent = page.getByRole('heading', { name: 'Agent credentials', exact: true })
  await expect(keys).toBeVisible()
  await expect(section.locator('xpath=ancestor::*[@data-content-panel]')).toHaveCount(0)
  for (const heading of [admin, keys, agent]) {
    await expect(heading.locator('xpath=ancestor::*[@data-content-panel]')).toHaveCount(1)
  }
  await expect(section.locator('[data-content-panel] [data-content-panel]')).toHaveCount(0)
  const enable = page.getByRole('table', { name: 'Access key list' }).getByRole('button', {
    name: 'Enable',
  })
  const labelFits = await enable.evaluate((button) => {
    const label = [...button.querySelectorAll('span')].find(
      (span) => span.textContent === 'Enable' && span.childElementCount === 0,
    )
    return label !== undefined && label.scrollWidth <= label.clientWidth
  })
  expect(labelFits).toBe(true)
  if (process.env.SETTINGS_SCREENSHOTS) {
    await keys.scrollIntoViewIfNeeded()
    await page.screenshot({ path: '/tmp/credentials-desktop.png' })
  }

  await page.setViewportSize({ width: 375, height: 900 })
  await page.getByRole('textbox', { name: 'Search' }).fill('prod')
  await expect(page).toHaveURL(/[?&]q=prod/)
  const filters = page.getByRole('group', { name: 'Filter access keys' })
  const bounds = await filters.evaluate((el) => ({ width: el.clientWidth, scroll: el.scrollWidth }))
  expect(bounds.scroll).toBeLessThanOrEqual(bounds.width + 1)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375)
  if (process.env.SETTINGS_SCREENSHOTS)
    await section.screenshot({ path: '/tmp/credentials-mobile.png' })
  const tableViewport = page.getByRole('group', { name: 'Access key list', exact: true })
  await expect(tableViewport).toHaveAttribute('tabindex', '0')
  await tableViewport.focus()
  await page.keyboard.press('ArrowRight')
  await expect.poll(() => tableViewport.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0)

  await page.evaluate(() => localStorage.setItem('gpt-load.theme', 'dark'))
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(keys.locator('xpath=ancestor::*[@data-content-panel]')).toHaveCSS(
    'background-color',
    'rgb(23, 27, 32)',
  )
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375)
  if (process.env.SETTINGS_SCREENSHOTS)
    await section.screenshot({ path: '/tmp/credentials-dark-mobile.png' })
})

test('retired access key URLs show not found without redirecting', async ({ page }) => {
  await mockAccessKeys(page)
  for (const path of ['/access-keys', '/access-keys?action=edit&access_key_id=1']) {
    await page.goto(path)
    await expect(page.getByRole('heading', { name: 'This page does not exist' })).toBeVisible()
    await expect(page).toHaveURL((url) => url.pathname + url.search === path)
  }
})

test('credential drawer deep links open the editor inside settings', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto(`${credentialsPath}&action=edit&access_key_id=1`, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  await expect(page).toHaveURL(/\/settings\?section=credentials&action=edit&access_key_id=1$/, {
    timeout: 60_000,
  })
  await expect(page.getByRole('dialog', { name: 'Edit access key' })).toBeVisible()
})

test('renders the collection and canonicalizes invalid route query params', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto('/settings?section=credentials&status=junk&page=0&action=bogus', {
    waitUntil: 'commit',
  })
  await expectAstryxDocument(page)
  await expect(page).toHaveURL(/\/settings\?section=credentials$/)

  await expect(page.getByRole('heading', { name: 'Client access keys', exact: true })).toBeVisible()
  const table = page.getByRole('table', { name: 'Access key list' })
  await expect(table).toBeVisible()
  await expect(table.getByText('prod key', { exact: true }).first()).toBeVisible()
  await expect(table.getByText('dev key', { exact: true }).first()).toBeVisible()
  // Masked only — no collection DTO ever carries plaintext.
  await expect(table.getByText(/sk-00000000\*\*\*\*0001/).first()).toBeVisible()
})

test('applies search and status filters through the route query', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  await expect(page.getByRole('table', { name: 'Access key list' })).toBeVisible()

  const filters = page.getByRole('group', { name: 'Filter access keys' })
  await expect(filters.getByRole('textbox', { name: 'Search' })).toBeVisible()
  for (const label of await filters.locator('label').all()) {
    expect((await label.boundingBox())?.height ?? 0).toBeLessThanOrEqual(1)
  }
  const status = page.getByRole('combobox', { name: 'Access key status overview' })
  await expect(status).toContainText('All (2)')
  await expect(page.getByText('Current access keys', { exact: true })).toHaveCount(0)
  const statusLabel = page.locator('label').filter({ hasText: /^Access key status overview$/ })
  for (const label of await statusLabel.all()) {
    expect((await label.boundingBox())?.height ?? 0).toBeLessThanOrEqual(1)
  }
  const { search, status: statusControl } = await accessKeyFilterBounds(page)
  expect(search.width).toBeGreaterThan(0)
  expect(statusControl.width).toBeGreaterThan(0)
  expect(Math.abs(search.y - statusControl.y)).toBeLessThan(1)
  expect(Math.abs(search.height - statusControl.height)).toBeLessThan(1)
  expect(search.x).toBeGreaterThanOrEqual(statusControl.x + statusControl.width)

  await page.getByRole('textbox', { name: 'Search' }).fill('prod')
  await expect(page).toHaveURL(/[?&]q=prod/)

  await page.getByRole('combobox', { name: 'Access key status overview' }).click()
  await page.getByRole('option', { name: /Disabled/ }).click()
  await expect(page).toHaveURL(/[?&]status=disabled/)

  const last = requests.collectionQueries.at(-1)
  expect(last?.get('q')).toBe('prod')
  expect(last?.get('status')).toBe('disabled')
})

test('stacks access key filters without overflow on narrow screens', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 })
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole('combobox', { name: 'Access key status overview' })).toBeVisible()
  await expect(page.getByRole('textbox', { name: 'Search' })).toBeVisible()

  const { search, status } = await accessKeyFilterBounds(page)
  expect(status.width).toBeGreaterThan(0)
  expect(search.width).toBeGreaterThan(0)
  expect(search.y).toBeGreaterThanOrEqual(status.y + status.height)
  expect(Math.abs(search.x - status.x)).toBeLessThan(1)
  expect(Math.abs(search.width - status.width)).toBeLessThan(1)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375)
})

test('clearing a specified expiration selects never expires', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'prod key')
  const expiration = drawer.getByRole('combobox', { name: 'Expiration', exact: true })
  await expiration.click()
  await page.getByRole('option', { name: 'Specific time' }).click()
  await expect(drawer.getByRole('combobox', { name: 'Expiration time', exact: true })).toBeVisible()

  await expiration.click()
  await page.getByRole('option', { name: 'Never expires' }).click()
  await expect(
    drawer.getByRole('combobox', { name: 'Expiration time', exact: true }),
  ).not.toBeVisible()
  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).fill('changed')
  await expect(drawer.getByRole('button', { name: 'Save changes' })).toBeEnabled()
})

test('creates an access key through the drawer', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  await page.getByRole('button', { name: 'Create access key' }).first().click()
  const drawer = page.getByRole('dialog', { name: 'Create access key' })
  await expect(drawer).toBeVisible()
  await expect(drawer.getByText('Impact summary', { exact: true })).toBeVisible()
  await expect(drawer.getByRole('button', { name: 'Create key' })).toBeVisible()
  await expect(drawer.getByText('Danger zone', { exact: true })).toHaveCount(0)
  await expect(drawer.getByRole('textbox', { name: /price multiplier/i })).toHaveCount(0)
  await expect(page).toHaveURL(/[?&]action=create/)

  await drawer.getByRole('textbox', { name: 'Name' }).fill('e2e created')
  await drawer.getByRole('button', { name: 'Create key' }).click()

  await expect.poll(() => requests.posts.length).toBe(1)
  expect(requests.posts[0]?.name).toBe('e2e created')
  expect(requests.posts[0]).not.toHaveProperty('price_multiplier')
  await expect(drawer).not.toBeVisible()
  await expect.poll(() => requests.collectionQueries.length).toBeGreaterThan(1)
})

test('keeps edit impact, readable blocker, and destructive actions separated on narrow screens', async ({
  page,
}) => {
  await mockAccessKeys(page)
  await page.setViewportSize({ width: 320, height: 900 })
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({ timeout: 60_000 })

  const drawer = await openEditDrawer(page, 'prod key')
  await expect(drawer.getByText('Impact summary', { exact: true })).toBeVisible()
  await expect(drawer.getByText('Danger zone', { exact: true })).toBeVisible()
  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).fill('')
  const blocker = drawer.locator('#access-key-save-blocker')
  await expect(blocker).toContainText('Enter a name')
  await expect(blocker).toHaveAttribute('aria-live', 'polite')
  await expect(blocker).not.toHaveCSS('white-space', 'nowrap')
  await page.setViewportSize({ width: 375, height: 900 })
  await expect(drawer.getByText('Impact summary', { exact: true })).toBeVisible()
  await expect(drawer.getByText('Danger zone', { exact: true })).toBeVisible()
})

test('save blocker offers an actionable link that focuses the offending control', async ({
  page,
}) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'prod key')

  // Name blocker → focuses the name input.
  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).fill('')
  const blocker = drawer.locator('#access-key-save-blocker')
  const fix = blocker.getByRole('button', { name: 'Fix this field' })
  await expect(fix).toBeVisible()
  await fix.click()
  await expect(drawer.getByRole('textbox', { name: 'Name Required', exact: true })).toBeFocused()

  // RPM blocker → focuses the RPM input.
  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).fill('back')
  await drawer.getByRole('textbox', { name: 'Requests per minute' }).fill('-2')
  await expect(blocker).toContainText('RPM must be a non-negative integer')
  await blocker.getByRole('button', { name: 'Fix this field' }).click()
  await expect(drawer.getByRole('textbox', { name: 'Requests per minute' })).toBeFocused()
})

test('save blocker focuses a permission scope control for an incomplete scope', async ({
  page,
}) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'prod key')
  const groups = drawer.getByRole('radiogroup', { name: 'Groups', exact: true })
  await groups.getByRole('radio', { name: 'Specified', exact: true }).click()
  const blocker = drawer.locator('#access-key-save-blocker')
  await expect(blocker).toContainText('Complete the permission scope')
  await expect(drawer.getByRole('button', { name: 'Save changes' })).toBeDisabled()

  // Start away from the scope so the link must perform the navigation itself.
  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).focus()
  await blocker.getByRole('button', { name: 'Fix this field' }).click()
  await expect(groups.getByRole('radio', { name: 'All', exact: true })).toBeFocused()
  await expect(groups).toBeInViewport()
})

test('a labelled custom model input adds with Enter without saving the form', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  const drawer = await openEditDrawer(page, 'prod key')
  await drawer
    .getByRole('radiogroup', { name: 'Models', exact: true })
    .getByRole('radio', { name: 'Specified', exact: true })
    .click()

  const model = drawer.getByRole('textbox', { name: 'Model ID or alias', exact: true })
  await expect(model).toBeVisible()
  await model.fill('custom-model')
  await model.press('Enter')
  await expect(model).toHaveValue('')
  await expect(drawer.getByRole('button', { name: 'Remove custom-model' })).toBeVisible()
  expect(requests.puts).toHaveLength(0)
})

test('scope options expose descriptions, chips and one-click clear', async ({ page }) => {
  const requests = await mockAccessKeys(page, {
    groups: [
      {
        ...prodGroupOption,
        id: 1,
        name: 'prod',
        models: ['gpt-4o', 'gpt-4o-mini'],
      },
      {
        ...prodGroupOption,
        id: 2,
        name: 'stale group',
        enabled: false,
        models: ['legacy-model'],
      },
    ],
  })
  await page.goto(`${credentialsPath}&action=edit&access_key_id=1`, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  const drawer = page.getByRole('dialog', { name: 'Edit access key' })
  await expect(drawer).toBeVisible()
  const groups = drawer.getByRole('radiogroup', { name: 'Groups', exact: true })
  await groups.getByRole('radio', { name: 'Specified', exact: true }).click()

  const search = drawer.getByRole('textbox', { name: 'Search Groups', exact: true })
  await expect(search).toBeVisible()
  await expect(drawer.getByText('prod', { exact: true })).toBeVisible()
  await expect(drawer.getByText('stale group', { exact: true })).toBeVisible()
  await search.fill('stale')
  await expect(drawer.getByText('stale group', { exact: true })).toBeVisible()
  await expect(drawer.getByText('prod', { exact: true })).toHaveCount(0)
  await search.fill('')

  const staleOption = drawer.getByRole('checkbox', { name: /stale group/ })
  await expect(staleOption).toBeEnabled()
  const prodOption = drawer.getByRole('checkbox', { name: /^prod/ })
  await expect(prodOption).not.toBeChecked()
  await prodOption.check()
  await expect(prodOption).toBeChecked()
  await expect(drawer.getByRole('button', { name: 'Remove prod' })).toBeVisible()
  await expect(drawer.getByText('1 selected')).toBeVisible()

  await drawer.getByRole('button', { name: 'Clear selected' }).click()
  await expect(prodOption).not.toBeChecked()
  await expect(drawer.getByRole('button', { name: 'Remove prod' })).toHaveCount(0)
  await expect(drawer.getByText('0 selected')).toBeVisible()
  expect(requests.puts).toHaveLength(0)
})

test('a disabled scope option keeps focusable semantics, description, click target, and enabled sibling behavior', async ({
  page,
}) => {
  await page.goto('/e2e/fixtures/w09-access-key-scope.html')
  const fixture = page.locator('#w09-scope')
  await expect(fixture).toBeVisible()

  const option = fixture.getByRole('checkbox', { name: /retired/ })
  await expect(option).toHaveAttribute('aria-disabled', 'true')
  await expect(option).not.toBeChecked()
  await expect(option).not.toHaveAttribute('disabled', '')
  await expect(option).toHaveAccessibleDescription(/Legacy Group/)
  await expect(option).toHaveAccessibleDescription(/Stale Group data/)
  await expect(option).toBeVisible()

  const box = await option.boundingBox()
  expect(box?.width).toBeGreaterThan(0)
  expect(box?.height).toBeGreaterThan(0)

  await option.focus()
  await expect(option).toBeFocused()
  await option.press('Space')
  await expect(option).not.toBeChecked()
  await option.click({ force: true })
  await expect(option).not.toBeChecked()

  const enabled = fixture.getByRole('checkbox', { name: /^prod/ })
  await expect(enabled).not.toHaveAttribute('aria-disabled', 'true')
  await enabled.click()
  await expect(fixture.locator('#w09-groups')).toHaveText('[1]')
  await expect(fixture.getByRole('button', { name: 'Remove prod' })).toBeVisible()
})

test('scope option entire row activates at the right edge on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/e2e/fixtures/w09-access-key-scope.html')
  const group = page.getByRole('group', { name: 'Select Groups' })
  const enabled = group.getByRole('checkbox', { name: 'prod' })
  const row = enabled.locator('xpath=../../../..')
  const box = await row.boundingBox()
  if (!box) throw new Error('Scope row is not visible')
  await page.mouse.click(box.x + box.width - 5, box.y + box.height / 2)
  await expect(enabled).toBeChecked()
  await enabled.press('Space')
  await expect(enabled).not.toBeChecked()
  await group.getByText('prod', { exact: true }).click()
  await expect(enabled).toBeChecked()
  await enabled.click()
  await expect(enabled).not.toBeChecked()
  const disabled = group.getByRole('checkbox', { name: 'retired' })
  const disabledBox = await disabled.locator('xpath=../../../..').boundingBox()
  if (!disabledBox) throw new Error('Disabled scope row is not visible')
  await page.mouse.click(
    disabledBox.x + disabledBox.width - 5,
    disabledBox.y + disabledBox.height / 2,
  )
  await expect(disabled).not.toBeChecked()
})

test('concurrency and reserved amounts are editable and visible', async ({ page }) => {
  const requests = await mockAccessKeys(page, { reservedQuota: true })
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const quotaDrawer = await openEditDrawer(page, 'prod key')
  await expect(quotaDrawer.getByText('Used $2.00, reserved $3.00, available $5.00')).toBeVisible()
  await expect(quotaDrawer.getByRole('progressbar', { name: 'Total limit' })).toHaveAttribute(
    'aria-valuenow',
    '50',
  )
  await quotaDrawer.getByRole('button', { name: 'Close' }).click()

  const drawer = await openEditDrawer(page, 'dev key')
  await drawer.getByRole('textbox', { name: 'Concurrency limit' }).fill('8')
  await drawer.getByRole('button', { name: 'Save changes' }).click()
  await expect.poll(() => requests.puts.length).toBe(1)
  expect(requests.puts[0]).toMatchObject({ id: 2, body: { concurrency_limit: 8 } })
  await expect(drawer).not.toBeVisible()
  const reopened = await openEditDrawer(page, 'dev key')
  await expect(reopened.getByRole('textbox', { name: 'Concurrency limit' })).toHaveValue('8')
})

test('the total cost limit uses the theme success tokens for remaining quota', async ({ page }) => {
  await mockAccessKeys(page, { quota: true })
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)
  const drawer = await openEditDrawer(page, 'prod key')
  const quota = drawer.getByRole('progressbar', { name: 'Total limit' })
  const amount = drawer.getByRole('textbox', { name: 'Limit (USD)', exact: true }).first()
  await expect(amount).toHaveCSS('font-family', /monospace/)
  await expect(quota).toHaveAttribute('aria-valuenow', '80')
  const root = quota.locator('xpath=../..')
  const fill = quota.locator('div').first()
  await expect(root).toHaveAttribute('data-variant', 'success')
  await root.evaluate((element) => {
    element.style.setProperty('--color-success', 'rgb(1, 2, 3)')
    element.style.setProperty('--color-success-bg', 'rgb(4, 5, 6)')
  })
  await expect(quota).toHaveCSS('background-color', 'rgb(4, 5, 6)')
  await expect(fill).toHaveCSS('background-color', 'rgb(1, 2, 3)')
})

test('save blocker focuses a cost limit control for an invalid amount', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'dev key')
  await drawer.getByRole('textbox', { name: 'Limit (USD)', exact: true }).first().fill('0')
  const blocker = drawer.locator('#access-key-save-blocker')
  await expect(blocker).toContainText('Check cost amounts or periods')
  await expect(drawer.getByRole('button', { name: 'Save changes' })).toBeDisabled()

  await drawer.getByRole('textbox', { name: 'Name Required', exact: true }).focus()
  await blocker.getByRole('button', { name: 'Fix this field' }).click()
  const totalLimit = drawer.getByRole('switch', { name: 'Enable total limit', exact: true })
  await expect(totalLimit).toBeFocused()
  await expect(totalLimit).toBeInViewport()
})

test('blocks route navigation while the drawer has unsaved edits', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'prod key')
  await expect(page).toHaveURL(/[?&]action=edit&access_key_id=1/)
  await drawer.getByRole('textbox', { name: 'Requests per minute' }).fill('30')

  await page.goBack()
  const blocker = page.getByRole('alertdialog')
  await expect(blocker).toBeVisible()
  await blocker.getByRole('button', { name: 'Continue editing' }).click()
  await expect(drawer).toBeVisible()
  await expect(page).toHaveURL(/access_key_id=1/)

  await page.goBack()
  const discard = page.getByRole('alertdialog')
  await expect(discard).toBeVisible()
  await discard.getByRole('button', { name: 'Discard changes' }).click()
  await expect(page).not.toHaveURL(/access_key_id=/)
})

test('edits an access key and toggles its status', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'dev key')
  await drawer.getByRole('textbox', { name: 'Requests per minute' }).fill('1200')
  await drawer.getByRole('button', { name: 'Save changes' }).click()

  await expect.poll(() => requests.puts.length).toBe(1)
  expect(requests.puts[0]?.id).toBe(2)
  expect(requests.puts[0]?.body?.rpm_limit).toBe(1200)
  await expect(drawer).not.toBeVisible()

  const table = page.getByRole('table', { name: 'Access key list' })
  await table.getByRole('button', { name: 'Enable' }).first().click()
  await expect.poll(() => requests.puts.length).toBe(2)
  expect(requests.puts[1]?.body?.status).toBe('active')
})

test('deletes an access key with typed confirmation', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const table = page.getByRole('table', { name: 'Access key list' })
  const prodRow = table.getByRole('row').filter({ hasText: 'prod key' })
  await prodRow.getByRole('button', { name: 'Delete' }).click()

  const dialog = page.getByRole('dialog', { name: 'Delete this access key?' })
  await expect(dialog).toBeVisible()
  const confirm = dialog.getByRole('button', { name: 'Delete access key' })
  await expect(confirm).toBeDisabled()

  await dialog.getByRole('textbox', { name: /Type prod key to confirm/ }).fill('prod key')
  await expect(confirm).toBeEnabled()
  await confirm.click()

  await expect.poll(() => requests.deletes).toEqual([1])
  await expect(dialog).not.toBeVisible()
  await expect(table.getByRole('cell', { name: 'prod key', exact: true })).toHaveCount(0)
})

test('resets cost-limit rules from the row action', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const table = page.getByRole('table', { name: 'Access key list' })
  const devRow = table.getByRole('row').filter({ hasText: 'dev key' })
  await devRow.getByRole('button', { name: 'Reset allowances' }).click()

  const dialog = page.getByRole('dialog', { name: 'Reset cost allowances?' })
  await expect(dialog).toBeVisible()
  const total = dialog.getByRole('checkbox', { name: 'Total allowance' })
  const periodic = dialog.getByRole('checkbox', { name: 'Every 1 days' })
  await expect(total).toBeFocused()
  await expect(total).toBeChecked()
  await expect(periodic).toBeChecked()
  await dialog
    .getByRole('strong')
    .filter({ hasText: /^Total allowance$/ })
    .click()
  await expect(total).not.toBeChecked()
  await total.press('Space')
  await expect(total).toBeChecked()
  await total.press('Space')
  await expect(total).not.toBeChecked()
  await dialog.getByRole('button', { name: 'Reset 1 rules' }).click()

  await expect.poll(() => requests.resets).toEqual([{ id: 2, body: { rule_ids: [12] } }])
})

test('rotates an access key inside the edit drawer', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const drawer = await openEditDrawer(page, 'prod key')
  await drawer.getByRole('button', { name: 'Rotate key' }).click()

  const dialog = page.getByRole('dialog', { name: 'Rotate this access key now?' })
  await expect(dialog).toBeVisible()
  await dialog.getByRole('button', { name: 'Rotate now' }).click()

  await expect.poll(() => requests.rotates).toEqual([1])
  await expect(dialog.getByText('New access key', { exact: true })).toBeVisible()
  await expect(dialog.getByText('sk-e2e-rotated-1')).toBeVisible()
})

test('reveals the access key on copy only', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'])
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  const table = page.getByRole('table', { name: 'Access key list' })
  await expect(table.getByText(/sk-00000000\*\*\*\*0001/).first()).toBeVisible()
  expect(requests.reveals).toHaveLength(0)

  await table.getByRole('button', { name: 'Copy access key' }).first().click()
  await expect.poll(() => requests.reveals).toEqual([1])
  await expect
    .poll(async () => page.evaluate(() => navigator.clipboard.readText()))
    .toBe('sk-e2e-revealed-1')
})

test('shows the administrator key source without exposing the secret', async ({ page }) => {
  await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  await expect(page.getByRole('heading', { name: 'Administrator sign-in key' })).toBeVisible()
  await expect(page.getByText('Environment variable').first()).toBeVisible()
})

test('creates an agent credential and shows the secret once', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  await expect(page.getByRole('heading', { name: 'Agent credentials', exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Create agent credential' }).first().click()

  const dialog = page.getByRole('dialog', { name: 'Create agent credential' })
  await expect(dialog).toBeVisible()
  await dialog.getByRole('textbox', { name: 'Name' }).fill('ops-agent')
  await dialog.getByRole('button', { name: 'Create credential' }).click()

  await expect.poll(() => requests.agentCredentialPosts.length).toBe(1)
  expect(requests.agentCredentialPosts[0]?.name).toBe('ops-agent')
  expect(requests.agentCredentialPosts[0]?.scopes).toEqual(['diagnostics:read'])

  // One-time secret surface stays inside the result dialog until dismissed.
  const secretDialog = page.getByRole('dialog', { name: 'Save this secret now' })
  await expect(secretDialog).toBeVisible()
  await expect(secretDialog.getByText('gla_e2e_secret_1')).toBeVisible()
  await secretDialog.getByRole('button', { name: 'Done' }).click()
  await expect(page.getByText('gla_e2e_secret_1')).not.toBeVisible()

  const table = page.getByRole('table', { name: 'Agent credential list' })
  await expect(table.getByText('ops-agent', { exact: true }).first()).toBeVisible()
})

test('disables an agent credential after confirmation', async ({ page }) => {
  const requests = await mockAccessKeys(page)
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expectAstryxDocument(page)

  // Seed one credential via the create flow so the row exists.
  await page.getByRole('button', { name: 'Create agent credential' }).first().click()
  const createDialog = page.getByRole('dialog', { name: 'Create agent credential' })
  await createDialog.getByRole('textbox', { name: 'Name' }).fill('ops-agent')
  await createDialog.getByRole('button', { name: 'Create credential' }).click()
  const secretDialog = page.getByRole('dialog', { name: 'Save this secret now' })
  await expect(secretDialog.getByText('gla_e2e_secret_1')).toBeVisible()
  await secretDialog.getByRole('button', { name: 'Done' }).click()

  const table = page.getByRole('table', { name: 'Agent credential list' })
  const row = table.getByRole('row').filter({ hasText: 'ops-agent' })
  await row.getByRole('button', { name: 'Disable' }).click()

  const confirm = page.getByRole('alertdialog', { name: 'Disable this agent credential?' })
  await expect(confirm).toBeVisible()
  await confirm.getByRole('button', { name: 'Disable' }).click()

  await expect.poll(() => requests.agentCredentialDisables).toEqual([1])
  await expect(row.getByText('Disabled', { exact: true })).toBeVisible()
})

test('access_key principals cannot reach the credentials section', async ({ page }) => {
  await mockAccessKeys(page, { principalType: 'access_key' })
  await page.goto(credentialsPath, { waitUntil: 'commit' })
  await expect(page).not.toHaveURL(/\/settings/, { timeout: 60_000 })
})
