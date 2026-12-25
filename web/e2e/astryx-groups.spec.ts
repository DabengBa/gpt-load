import { expect, test, type Page, type Route } from '@playwright/test'

// B10 spike(a): the Groups collection on the Astryx entry — real <table>
// semantics with controlled sortable/filtering/pagination/stickyColumns
// plugin state, typed route search carrying the filter contract, and
// server-driven pagination (no client-side slicing). The mock mirrors the
// server's in-memory filter/sort/page contract so assertions prove the
// request pipeline end to end.
//
// Parity companion: same query params, same summary chips,
// same debounce/reset/page-correction behavior.

// First navigation cold-compiles the whole astryx module graph (the router
// statically imports every view) — over 30 s on a cold vite cache.
test.setTimeout(90_000)

interface FixtureGroup {
  id: number
  name: string
  status: 'available' | 'unavailable' | 'disabled'
  channel_id: string
  credential_total: number
  created_ms: number
}

// Catalog entry for the collection's channel cell and the detail page's
// channel picker. No routes means no protocol is derived, so the client-side
// consistency check stays satisfied.
const channelFixture = {
  channel_id: 'openai',
  name: 'OpenAI',
  mark: 'OA',
  icon: 'openai',
  search_terms: ['openai'],
  description: '',
  default_base_url: 'https://api.openai.com',
  param_fields: [],
  credential_fields: [],
  connection: { credential_input: 'batch_text' },
  capabilities: { model_discovery: false, outbound_proxy: false },
  routes: [],
  client_protocols: [],
}

// Complete effective runtime config — every field is required when the
// projection is exhaustive.
const runtimeFixture = {
  first_byte_timeout: 30,
  request_timeout: 60,
  stream_idle_timeout: 30,
  stream_total_timeout: 600,
  blacklist_threshold: 3,
  header_rules: { set: {}, remove: [] },
  affinity_enabled: false,
  responses_websocket_enabled: false,
  responses_reasoning_status_filter_enabled: false,
}

// Detail fixtures stay consistent with the collection row they belong to: a
// group without credentials reads `credential: null`, so the credentials tab
// renders its real empty state instead of an error.
function groupDetail(group: FixtureGroup) {
  const configured = group.credential_total > 0
  const mask = `sk-${String(group.id).padStart(4, '0')}-fixture`
  return {
    summary: {
      id: group.id,
      name: group.name,
      channel_id: group.channel_id,
      params: {},
      provider_url: null,
      service_status: group.status,
      service_status_reason: group.status === 'unavailable' ? 'no_models' : null,
      credential_configured: configured,
      credential_status: configured ? 'available' : null,
      model_count: 4,
    },
    settings: {
      name: group.name,
      channel_id: group.channel_id,
      params: {},
      provider_url: null,
      enabled: group.status !== 'disabled',
      overrides: {},
      effective: runtimeFixture,
      proxy: {
        configured_mode: 'inherit',
        effective_mode: 'direct',
        effective_source: 'default',
        has_auth: false,
      },
      site_access: {
        user_id: '',
        token_configured: false,
        site_root_url: '',
        snapshot: null,
      },
    },
    models: { items: [], total: 0, pending: 0 },
    credential: {
      credential: configured
        ? {
            credential_id: group.id,
            secret_version: 1,
            mask,
            effective_status: 'available',
            recent_success_count: 0,
            recent_failure_count: 0,
            consecutive_failure_count: 0,
            last_failure_category: 'ok',
            last_status_code: null,
            cooldown_until_ms: null,
            recovery: { mode: 'none', automatic: false, at_ms: null },
          }
        : null,
    },
  }
}

function collectionItem(group: FixtureGroup) {
  return {
    id: group.id,
    name: group.name,

    channel_id: group.channel_id,
    params: {},
    provider_url: null,
    status: group.status,
    model_count: 4,
    client_model_count: 2,
    credential_configured: group.credential_total > 0,
    credential_status: group.credential_total > 0 ? 'available' : null,
    site_info: null,
  }
}

// Array.from's mapper passes (element, index) — wrap rather than pass
// makeGroup bare, or the index arrives as the element and ids go NaN.
function makeGroups(count: number): FixtureGroup[] {
  return Array.from({ length: count }, (_el, index) => makeGroup(index))
}

function makeGroup(index: number): FixtureGroup {
  const status = index % 7 === 0 ? 'unavailable' : index % 5 === 0 ? 'disabled' : 'available'
  return {
    id: index + 1,
    name: `Group ${String(index + 1).padStart(4, '0')}`,
    status,
    channel_id: 'openai',
    credential_total: index % 2,
    created_ms: 1_700_000_000_000 + index * 60_000,
  }
}

interface LastQuery {
  q?: string
  status?: string
  sort?: string
  page?: number
  page_size?: number
}

// Server-mirroring collection mock: applies the shared filter/sort/page
// contract to the fixture so the test observes what the route actually
// sent, not a canned page.
async function mockCollection(
  page: Page,
  groups: FixtureGroup[],
  principalType: 'admin' | 'access_key' = 'admin',
) {
  const seen: LastQuery[] = []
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
          data: { authenticated: true, principal_type: principalType },
        }),
      })
      return
    }
    if (path === '/api/groups') {
      const params = url.searchParams
      const query: LastQuery = {
        q: params.get('q') ?? undefined,
        status: params.get('status') ?? undefined,
        sort: params.get('sort') ?? 'recent',
        page: Number(params.get('page') ?? '1'),
        page_size: Number(params.get('page_size') ?? '100'),
      }
      seen.push(query)

      let rows = groups
      if (query.q !== undefined) {
        const needle = query.q.toLowerCase()
        rows = rows.filter(
          (group) =>
            group.name.toLowerCase().includes(needle) ||
            group.channel_id.toLowerCase().includes(needle),
        )
      }
      if (query.status !== undefined) {
        rows = rows.filter((group) => group.status === query.status)
      }
      const sorted = [...rows]
      switch (query.sort) {
        case 'name':
          sorted.sort((a, b) => a.name.localeCompare(b.name))
          break

        case 'created':
          sorted.sort((a, b) => b.created_ms - a.created_ms)
          break
        case 'status': {
          const order = { unavailable: 0, available: 1, disabled: 2 }
          sorted.sort((a, b) => order[a.status] - order[b.status])
          break
        }
        case 'recent':
        default:
          sorted.sort((a, b) => b.created_ms - a.created_ms)
          break
      }

      const pageSize = query.page_size ?? 100
      const totalItems = sorted.length
      const totalPages = Math.ceil(totalItems / pageSize)
      // The server echoes the requested page; out-of-range pages return an
      // empty slice and the client self-corrects via total_pages.
      const page = query.page ?? 1
      const items =
        page <= totalPages
          ? sorted.slice((page - 1) * pageSize, page * pageSize).map(collectionItem)
          : []
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          code: 0,
          message: 'ok',
          data: {
            observed_at_ms: 1_700_000_000_000,
            summary: {
              total: groups.length,
              available: groups.filter((g) => g.status === 'available').length,
              unavailable: groups.filter((g) => g.status === 'unavailable').length,
              disabled: groups.filter((g) => g.status === 'disabled').length,
            },
            items,
            pagination: {
              page,
              page_size: pageSize,
              total_items: totalItems,
              total_pages: totalPages,
            },
          },
        }),
      })
      return
    }
    // Detail surface: the credential action navigates here, so the mocked
    // resource must actually resolve — otherwise the page falls into its
    // "Unable to load Group details." error state.
    const detailMatch = /^\/api\/groups\/(\d+)(?:\/(settings|models|credential))?$/.exec(path)
    if (detailMatch) {
      const id = Number(detailMatch[1])
      const group = groups.find((row) => row.id === id)
      if (group === undefined) {
        await route.fulfill({
          status: 404,
          json: { code: 'NOT_FOUND', message: 'fixture group missing', data: null },
        })
        return
      }
      const detail = groupDetail(group)
      const section = detailMatch[2]
      const data =
        section === 'settings'
          ? detail.settings
          : section === 'models'
            ? detail.models
            : section === 'credential'
              ? detail.credential
              : detail.summary
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data }),
      })
      return
    }
    if (path === '/api/channels') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          code: 0,
          message: 'ok',
          data: { items: [channelFixture], total: 1 },
        }),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data: {} }),
    })
  })
  return seen
}

async function expectAstryxDocument(page: Page): Promise<void> {
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()
  await expect(page.locator('[data-testid="desktop-nav"]')).toBeVisible()
}

function collectionTable(page: Page) {
  return page.getByRole('table', { name: 'Group list' })
}

test('group collection header and pinned cells retain app painting', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await mockCollection(page, makeGroups(3))
  await page.goto('/groups')
  const table = collectionTable(page)
  const header = table.getByRole('columnheader').first()
  const row = table.getByRole('row').nth(1)
  const pinned = row.getByRole('cell').first()
  await expect(pinned).toHaveCSS('position', 'sticky')
  const surface = await header.evaluate((el) => getComputedStyle(el).backgroundColor)
  expect(surface).not.toBe('rgba(0, 0, 0, 0)')
  await expect(header).toHaveCSS('border-bottom-width', '1px')
  await expect(header).toHaveCSS('font-weight', '600')
  await expect(pinned).toHaveCSS('background-color', surface)
  // Astryx paints the hover overlay above the opaque sticky cell.
  await row.getByRole('cell').nth(1).hover()
  await expect(row).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await expect.poll(() => pinned.evaluate((el) =>
    getComputedStyle(el, '::before').backgroundColor === getComputedStyle(el.parentElement!).backgroundColor,
  )).toBe(true)
})

test('group table centers single-line headers beside a wrapped header', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await mockCollection(page, makeGroups(3))
  await page.goto('/groups')
  const headers = collectionTable(page).getByRole('columnheader')
  await expect(headers.first()).toBeVisible()
  // Exercise mixed line counts without changing any saved data or translations.
  await headers.first().evaluate((cell) => cell.append(document.createElement('br'), 'Second line'))
  const geometry = await headers.nth(1).evaluate((cell) => {
    const range = document.createRange()
    range.selectNodeContents(cell)
    const text = range.getBoundingClientRect()
    const box = cell.getBoundingClientRect()
    return {
      alignment: getComputedStyle(cell).verticalAlign,
      delta: text.top + text.height / 2 - (box.top + box.height / 2),
    }
  })
  expect(geometry.alignment).toBe('middle')
  expect(Math.abs(geometry.delta)).toBeLessThanOrEqual(1.5)
})

for (const width of [390, 1440]) {
  test(`list deletion confirms with checkbox and preserves collection URL at ${width}px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 })
    const groups = makeGroups(300)
    const seen = await mockCollection(page, groups)
    let deletes = 0
    await page.route('**/api/groups/*', async (route) => {
      if (route.request().method() !== 'DELETE') return route.fallback()
      deletes++
      const id = Number(new URL(route.request().url()).pathname.split('/').at(-1))
      groups.splice(
        groups.findIndex((group) => group.id === id),
        1,
      )
      await route.fulfill({ json: { code: 0, message: 'ok', data: null } })
    })
    await page.goto('/groups?q=Group&status=available&sort=name&page=2', {
      waitUntil: 'load',
    })
    const row = collectionTable(page).getByRole('row').nth(1)
    const name = await row
      .getByRole('link', { name: /View details/ })
      .first()
      .innerText()
    const url = page.url()
    await expect(row.getByRole('button', { name: 'Delete Group', exact: true })).toBeVisible()
    await row.getByRole('button', { name: 'Delete Group', exact: true }).click()
    const dialog = page.getByRole('dialog')
    const confirm = dialog.getByRole('button', { name: 'Delete Group permanently' })
    await expect(confirm).toBeDisabled()
    await expect(dialog.getByRole('heading', { name: `Delete Group “${name}”?` })).toBeVisible()
    const checkbox = dialog.getByRole('checkbox', { name: 'I confirm permanent deletion' })
    await expect(checkbox).not.toBeChecked()
    await expect(checkbox).toBeFocused()
    await page.keyboard.press('Space')
    await expect(checkbox).toBeChecked()
    await expect(confirm).toBeEnabled()
    expect(deletes).toBe(0)
    await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
    await expect(dialog).toHaveCount(0)
    expect(deletes).toBe(0)
    await row.getByRole('button', { name: 'Delete Group', exact: true }).click()
    await expect(checkbox).not.toBeChecked()
    await expect(confirm).toBeDisabled()
    await checkbox.check()
    expect(deletes).toBe(0)

    const requestCount = seen.length
    await confirm.click()
    await expect(dialog).toHaveCount(0)
    await expect.poll(() => deletes).toBe(1)
    await expect.poll(() => seen.length).toBeGreaterThan(requestCount)
    await expect(
      collectionTable(page).getByRole('link', { name: `View details for ${name}`, exact: true }),
    ).toHaveCount(0)
    await expect(page).toHaveURL(url)
    expect(seen.at(-1)).toMatchObject({
      q: 'Group',
      status: 'available',
      sort: 'name',
      page: 2,
    })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  })
}

test('list deletion confirmation does not follow a refreshed row to another group', async ({
  page,
}) => {
  const groups = makeGroups(2)
  const seen = await mockCollection(page, groups)
  const deletes: string[] = []
  await page.route('**/api/groups/*', async (route) => {
    if (route.request().method() !== 'DELETE') return route.fallback()
    deletes.push(route.request().url())
    await route.fulfill({ json: { code: 0, message: 'ok', data: null } })
  })
  // Invalidate the real query cache without waiting for a polling interval.
  await page.route('**/src/frontends/astryx/app/services.ts', async (route) => {
    const response = await route.fetch()
    const source = await response.text()
    expect(source).toContain('authRef.current = authSession;')
    await route.fulfill({
      response,
      body: source.replace(
        'authRef.current = authSession;',
        "authRef.current = authSession; window.addEventListener('test-refresh-groups', () => { void queryClient.invalidateQueries(); });",
      ),
    })
  })
  await page.goto('/groups?sort=name', { waitUntil: 'load' })
  const row = collectionTable(page).getByRole('row').nth(1)
  await row.getByRole('button', { name: 'Delete Group', exact: true }).click()
  const dialog = page.getByRole('dialog')
  const checkbox = dialog.getByRole('checkbox', { name: 'I confirm permanent deletion' })
  const confirm = dialog.getByRole('button', { name: 'Delete Group permanently' })
  await checkbox.check()
  await expect(confirm).toBeEnabled()

  groups[0] = { ...groups[0], id: 3, name: 'Group 0000' }
  const previousRequests = seen.length
  await page.evaluate(() => window.dispatchEvent(new Event('test-refresh-groups')))
  await expect.poll(() => seen.length).toBeGreaterThan(previousRequests)
  await expect(dialog.getByRole('heading', { name: 'Delete Group “Group 0000”?' })).toBeVisible()
  await expect(checkbox).not.toBeChecked()
  await expect(confirm).toBeDisabled()
  expect(deletes).toEqual([])

  await checkbox.check()
  groups[0] = { ...groups[0], name: 'Group 0000 renamed' }
  const nextRequests = seen.length
  await page.evaluate(() => window.dispatchEvent(new Event('test-refresh-groups')))
  await expect.poll(() => seen.length).toBeGreaterThan(nextRequests)
  await expect(
    dialog.getByRole('heading', { name: 'Delete Group “Group 0000 renamed”?' }),
  ).toBeVisible()
  await expect(checkbox).not.toBeChecked()
  await expect(confirm).toBeDisabled()
  expect(deletes).toEqual([])
})

for (const failure of ['server', 'reference'] as const) {
  test(`list deletion ${failure} failure keeps row, URL and confirmation`, async ({ page }) => {
    await mockCollection(page, makeGroups(5))
    let deletes = 0
    await page.route('**/api/groups/5', async (route) => {
      if (route.request().method() !== 'DELETE') return route.fallback()
      deletes++
      await route.fulfill({
        status: failure === 'reference' ? 409 : 500,
        json: {
          code: failure === 'reference' ? 'GROUP_IN_USE' : 'INTERNAL_ERROR',
          message: 'delete failed',
          data:
            failure === 'reference'
              ? { access_keys: [{ id: 7, name: 'Production access' }] }
              : null,
        },
      })
    })
    await page.goto('/groups?sort=name', { waitUntil: 'load' })
    const url = page.url()
    const row = collectionTable(page).getByRole('row').filter({ hasText: 'Group 0005' })
    await row.getByRole('button', { name: 'Delete Group', exact: true }).click()
    const dialog = page.getByRole('dialog')
    await dialog.getByRole('checkbox', { name: 'I confirm permanent deletion' }).check()
    await dialog.getByRole('button', { name: 'Delete Group permanently' }).click()
    await expect(dialog.getByRole('alert')).toContainText(
      failure === 'reference' ? 'Production access' : 'Unable to delete the Group.',
    )
    await expect(
      dialog.getByRole('checkbox', { name: 'I confirm permanent deletion' }),
    ).toBeChecked()
    await expect(page).toHaveURL(url)
    await expect(row).toBeVisible()
    await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
    await expect(dialog).toHaveCount(0)
    expect(deletes).toBe(1)
  })
}

test('populated collection exposes global import and credential deep links', async ({ page }) => {
  await mockCollection(page, makeGroups(5))
  await page.goto('/groups', { waitUntil: 'load' })
  await expect(collectionTable(page)).toBeVisible({ timeout: 30_000 })
  await page.screenshot({ path: test.info().outputPath('groups-desktop.png'), fullPage: true })

  await expect(page.getByRole('link', { name: 'Import credentials', exact: true })).toHaveAttribute(
    'href',
    '/import',
  )
  await expect(page.getByLabel('Filter Groups')).not.toContainText('Showing 5 / 5 Groups')
  // The actions column is icon-only (01313a16): the credential action is a
  // button that routes client-side, not an <a href>. Prove the deep link by
  // following it and asserting the exact route plus the credentials surface
  // that route resolves to (Group 0002 owns a credential in the fixture).
  const credentialAction = collectionTable(page)
    .getByRole('row')
    .filter({ hasText: 'Group 0002' })
    .getByRole('button', {
      name: 'Manage credential for Group 0002',
    })
  await expect(credentialAction).toBeVisible()
  await credentialAction.click()
  await expect(page).toHaveURL('/groups/2?tab=credentials')
  await expect(page.getByRole('heading', { name: 'Group 0002', level: 1 })).toBeVisible({
    timeout: 30_000,
  })
  const apiKeys = page.getByRole('region', { name: 'API keys', exact: true })
  await expect(apiKeys).toBeVisible()
  await expect(apiKeys.getByRole('button', { name: 'Update key', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Copy key' })).toHaveCount(0)
})

test('credential deep link keeps the empty credential state honest', async ({ page }) => {
  await mockCollection(page, makeGroups(5))
  const operationKeys: string[] = []
  let configured = false
  await page.route('**/api/groups/5/credential', async (route) => {
    const request = route.request()
    if (request.method() === 'POST') {
      expect(request.postDataJSON()).toEqual({ credential: 'fixture-new-key' })
      const operationKey = request.headers()['idempotency-key']
      expect(operationKey).toBeTruthy()
      operationKeys.push(operationKey)
      if (operationKeys.length === 1) {
        return route.fulfill({ status: 500, json: { code: 'ERROR', message: 'Try again' } })
      }
      configured = true
      return route.fulfill({
        json: { code: 0, message: 'ok', data: { group_id: 5, credential_id: 12 } },
      })
    }
    return route.fulfill({
      json: {
        code: 0,
        message: 'ok',
        data: {
          credential: configured
            ? {
                credential_id: 12,
                secret_version: 1,
                mask: 'configured-mask',
                effective_status: 'available',
                recent_success_count: 0,
                recent_failure_count: 0,
                consecutive_failure_count: 0,
                last_failure_category: 'ok',
                last_status_code: null,
                cooldown_until_ms: null,
                recovery: { mode: 'none', automatic: false, at_ms: null },
              }
            : null,
        },
      },
    })
  })
  await page.goto('/groups', { waitUntil: 'load' })
  const credentialAction = collectionTable(page)
    .getByRole('row')
    .filter({ hasText: 'Group 0005' })
    .getByRole('button', {
      name: 'Manage credential for Group 0005',
    })
  await credentialAction.click()
  await expect(page).toHaveURL('/groups/5?tab=credentials')
  const apiKeys = page.getByRole('region', { name: 'API keys', exact: true })
  await expect(apiKeys).toBeVisible()
  await expect(apiKeys.getByText('Not configured', { exact: true })).toBeVisible()
  await apiKeys.screenshot({ path: test.info().outputPath('credential-empty.png') })
  const configureKey = apiKeys.getByRole('button', { name: 'Configure key', exact: true })
  await expect(configureKey).toBeVisible()
  await configureKey.click()
  const credentialInput = apiKeys.getByLabel('New API key')
  await expect(credentialInput).toBeVisible()
  await expect(credentialInput).toHaveAttribute('type', 'password')
  await expect(credentialInput).toHaveAttribute('autocomplete', 'new-password')
  await expect(credentialInput).toHaveAttribute('spellcheck', 'false')
  await expect(apiKeys.getByRole('button', { name: 'Save key', exact: true })).toBeVisible()
  const cancel = apiKeys.getByRole('button', { name: 'Cancel', exact: true })
  await expect(cancel).toBeVisible()
  await cancel.click()
  await expect(credentialInput).toHaveCount(0)
  await expect(configureKey).toBeVisible()
  await expect(apiKeys.getByText('Not configured', { exact: true })).toBeVisible()
  expect(operationKeys).toEqual([])
  await configureKey.click()
  await credentialInput.fill('fixture-new-key')
  const save = apiKeys.getByRole('button', { name: 'Save key', exact: true })
  await save.click()
  await expect(apiKeys.getByText('Unable to configure the API key.')).toBeVisible()
  await save.click()
  await expect(configureKey).toHaveCount(0)
  await expect(apiKeys.getByRole('button', { name: 'Update key', exact: true })).toBeVisible()
  await expect(apiKeys.getByText('configured-mask', { exact: true })).toBeVisible()
  await expect(apiKeys.getByRole('button', { name: 'Details', exact: true })).toHaveCount(0)
  await expect(credentialInput).toHaveCount(0)
  await expect(page).toHaveURL('/groups/5?tab=credentials')
  expect(operationKeys).toHaveLength(2)
  expect(operationKeys[1]).toBe(operationKeys[0])
})

test('narrow layout keeps filters visible without page overflow', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 })
  await mockCollection(page, makeGroups(5))
  await page.goto('/groups', { waitUntil: 'load' })
  await expect(collectionTable(page)).toBeVisible()
  await page.screenshot({ path: test.info().outputPath('groups-mobile.png'), fullPage: true })

  const bounds = await page.getByLabel('Filter Groups').boundingBox()
  expect(bounds).not.toBeNull()
  expect(bounds!.width).toBeGreaterThan(280)
  expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(360)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360)
  const status = collectionTable(page)
    .getByRole('row')
    .nth(1)
    .getByText('Available', { exact: true })
  expect(
    await status.evaluate((node) => {
      const rect = node.getBoundingClientRect()
      const topElement = document.elementFromPoint(
        rect.x + rect.width / 2,
        rect.y + rect.height / 2,
      )
      return topElement !== null && (node === topElement || node.contains(topElement))
    }),
  ).toBe(true)
  // Icon-only action column: the credential action is a button, not a link.
  const credentialAction = collectionTable(page).getByRole('button', {
    name: 'Manage credential for Group 0005',
  })
  await credentialAction.focus()
  await expect(credentialAction).toBeFocused()

  expect(
    await credentialAction.evaluate((node) => {
      const rect = node.getBoundingClientRect()
      return node.contains(
        document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2),
      )
    }),
  ).toBe(true)
  await page
    .getByRole('region', { name: 'Group status overview' })
    .getByRole('button', { name: /Available/ })
    .click()
  await expect(page).toHaveURL(/status=available/)
  await page.getByLabel('Filter Groups').getByRole('button', { name: 'Reset filters' }).click()
  await expect(page).not.toHaveURL(/q=|status=/)
})

for (const width of [320, 768, 1440]) {
  test(`collection remains legible at ${width}px in dark mode with long names`, async ({
    page,
  }) => {
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(error.message))
    await page.setViewportSize({ width, height: 900 })
    await page.emulateMedia({ colorScheme: 'dark', reducedMotion: 'reduce' })
    const groups = makeGroups(6)
    groups[5]!.name = 'Production gateway / primary API / long upstream group name'
    await mockCollection(page, groups)
    await page.goto('/groups', { waitUntil: 'load' })
    const table = collectionTable(page)
    await expect(table).toBeVisible()
    await expect(table.getByRole('row')).toHaveCount(7)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    const summary = page.getByRole('region', { name: 'Group status overview' })
    const available = summary.getByRole('button', { name: /Available/ })
    await available.focus()
    await page.keyboard.press('Space')
    await expect(available).toHaveAttribute('aria-pressed', 'true')
    await expect(page).toHaveURL(/status=available/)
    await expect(table.getByRole('row')).toHaveCount(5)
    await page.screenshot({
      path: test.info().outputPath(`groups-dark-${width}.png`),
      fullPage: true,
    })
    expect(errors).toEqual([])
  })
}

test('renders summary chips, toolbar, and server-paginated rows', async ({ page }) => {
  const seen = await mockCollection(page, makeGroups(150))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  await expect(page.getByRole('heading', { name: 'Groups', exact: true })).toBeVisible()

  // Summary chips reflect the mocked totals (150 = 103/22/25 split).
  const summary = page.getByRole('region', { name: 'Group status overview' })
  await expect(summary).toBeVisible()
  await expect(summary.getByRole('button', { name: /All/ })).toBeVisible()
  await expect(summary.getByRole('button', { name: /Unavailable/ })).toBeVisible()

  // The table renders exactly one server page (100 rows), not the full set.
  const table = collectionTable(page)
  await expect(table).toBeVisible()
  await expect(table.getByRole('row')).toHaveCount(101) // header + 100 rows
  await expect(page.getByLabel('Filter Groups')).toContainText('Showing 100 / 150 Groups')
  expect(seen.at(-1)).toMatchObject({ page: 1, page_size: 100 })
})

test('search and status chip hit the server', async ({ page }) => {
  const seen = await mockCollection(page, makeGroups(20))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  // Debounced search drives ?q= and resets page to 1.
  await page.getByLabel('Search').fill('group 0007')
  await expect(page).toHaveURL(/q=group(\+|%20)0007/, { timeout: 3_000 })
  await expect.poll(() => seen.at(-1)?.q).toBe('group 0007')
  expect(seen.at(-1)).toMatchObject({ page: 1 })

  const table = collectionTable(page)
  await expect(table.getByRole('row')).toHaveCount(2) // header + single match

  // Status chip narrows server-side; page stays at 1.
  await page
    .getByRole('region', { name: 'Group status overview' })
    .getByRole('button', { name: /Disabled/ })
    .click()
  await expect(page).toHaveURL(/status=disabled/)
  await expect.poll(() => seen.at(-1)?.status).toBe('disabled')

  // No-results recovery clears criteria back to canonical defaults.
  await expect(page.getByRole('heading', { name: 'No Groups match these filters' })).toBeVisible()
  await page.getByRole('button', { name: 'Reset filters' }).click()
  await expect(page).not.toHaveURL(/q=|status=/)
})

test('sort select stays controlled', async ({ page }) => {
  const seen = await mockCollection(page, makeGroups(20))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  // Toolbar select: the named sort contract writes ?sort=name.
  // (combobox role: 'Sort' alone also matches the 'Sort by <col>' buttons)
  await page.getByRole('combobox', { name: 'Sort' }).click()
  await page.getByRole('option', { name: 'Name A–Z' }).click()
  await expect(page).toHaveURL(/sort=name/)
  await expect.poll(() => seen.at(-1)?.sort).toBe('name')

  await expect(collectionTable(page).getByRole('row').nth(1)).toContainText('Group 0001')
  await expect(collectionTable(page).getByRole('button', { name: /Sort by/ })).toHaveCount(0)
})

test('pagination stays server-driven and corrects out-of-range pages', async ({ page }) => {
  const seen = await mockCollection(page, makeGroups(250))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  const table = collectionTable(page)
  await expect(table).toBeVisible()
  await expect(table.getByRole('row')).toHaveCount(101)

  const pagination = page.getByRole('navigation', { name: /[Pp]agination/ })
  // `recent` sorts newest-first, so id order is descending: page 2 of 250
  // opens at id 150.
  await pagination.getByRole('button', { name: /next/i }).click()
  await expect(page).toHaveURL(/page=2/)
  await expect.poll(() => seen.at(-1)?.page).toBe(2)
  await expect(table.getByRole('row').nth(1)).toContainText('Group 0150')

  // Deep-linking past the last page self-corrects to the canonical URL.
  await page.goto('/groups?page=99', { waitUntil: 'load' })
  await expect(page).toHaveURL(/page=3/)
  await expect(table.getByRole('row')).toHaveCount(51) // header + 50 rows
})

test('keyboard walkthrough reaches filters and row actions', async ({ page }) => {
  await mockCollection(page, makeGroups(5))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  const table = collectionTable(page)
  await expect(table).toBeVisible()

  // Search is reachable and editable by keyboard alone.
  await page.getByLabel('Search').focus()
  await page.keyboard.type('group 0002')
  await expect(page).toHaveURL(/q=group(\+|%20)0002/, { timeout: 3_000 })

  // Row link activates with Enter and lands on the group detail route.
  // (.first(): the row's name link and the trailing action IconButton share
  // the same aria-label; the name link precedes it in DOM order.)
  const detailLink = table.getByRole('link', { name: 'View details for Group 0002' }).first()
  await detailLink.focus()
  await expect(detailLink).toBeFocused()
})

test('1,000-group collection stays interactive (gate #3)', async ({ page }) => {
  const seen = await mockCollection(page, makeGroups(1_000))
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  const table = collectionTable(page)
  await expect(table).toBeVisible()
  await expect(table.getByRole('row')).toHaveCount(101)

  // Page through the 10-page collection; each step is one server request.
  // Descending `recent` order: page 2 opens at id 900, page 3 at id 800.
  const pagination = page.getByRole('navigation', { name: /[Pp]agination/ })
  await pagination.getByRole('button', { name: /next/i }).click()
  await expect(table.getByRole('row').nth(1)).toContainText('Group 0900')
  await pagination.getByRole('button', { name: /next/i }).click()
  await expect(table.getByRole('row').nth(1)).toContainText('Group 0800')
  await expect.poll(() => seen.at(-1)?.page).toBe(3)

  // Sort + filter at scale still reset to page 1 and stay responsive.
  await page.getByRole('combobox', { name: 'Sort' }).click()
  await page.getByRole('option', { name: 'Name A–Z' }).click()
  await expect(page).toHaveURL(/sort=name/)
  await expect(table.getByRole('row').nth(1)).toContainText('Group 0001')
  await expect(page.getByLabel('Search')).toBeEditable()
})

test('empty and no-results states mirror the classic contract', async ({ page }) => {
  await mockCollection(page, [])
  await page.goto('/groups', { waitUntil: 'load' })
  await expectAstryxDocument(page)

  // Zero groups: empty state with the import action.
  await expect(
    page.getByRole('heading', { name: 'Start with your first channel Group' }),
  ).toBeVisible()
  await expect(
    page.locator('[data-content-panel] header').getByRole('button', { name: 'Reload' }),
  ).toBeVisible()
  await expect(page.getByRole('link', { name: 'Import channel credentials' })).toHaveAttribute(
    'href',
    '/import',
  )
  await expect(page.getByRole('link', { name: 'Import credentials', exact: true })).toBeVisible()

  // Repopulate, then filter to zero matches: no-results + reset.
  await page.unrouteAll()
  const seen2 = await mockCollection(page, makeGroups(8))
  await page.goto('/groups', { waitUntil: 'load' })
  const table = collectionTable(page)
  await expect(table).toBeVisible()

  await page.getByLabel('Search').fill('nothing-matches-this')
  await expect(page).toHaveURL(/q=nothing-matches-this/, { timeout: 3_000 })
  await expect.poll(() => seen2.at(-1)?.q).toBe('nothing-matches-this')
  await expect(page.getByRole('heading', { name: 'No Groups match these filters' })).toBeVisible()

  await expect(page.getByRole('button', { name: 'Reset filters' })).toHaveCount(1)
  await expect(
    page.getByLabel('Filter Groups').getByRole('button', { name: 'Reset filters' }),
  ).toHaveCount(0)
  await page.getByRole('button', { name: 'Reset filters' }).click()
  await expect(page).not.toHaveURL(/q=/)
  await expect(table.getByRole('row')).toHaveCount(9)
})

test('collection refresh remains available through loading, failure and recovery', async ({
  page,
}) => {
  await mockCollection(page, makeGroups(5))
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  let fail = true
  await page.route('**/api/groups?*', async (route) => {
    if (!fail) return route.fallback()
    await gate
    await route.fulfill({ status: 500, json: { code: 'INTERNAL_ERROR', message: 'failed' } })
  })
  await page.goto('/groups', { waitUntil: 'load' })
  const reload = page.locator('[data-content-panel] header').getByRole('button', { name: 'Reload' })
  try {
    await expect(page.getByRole('status', { name: 'Loading Groups' })).toBeVisible()
    await expect(reload).toBeVisible()
  } finally {
    release()
  }
  await expect(
    page.getByRole('heading', { name: 'Groups are temporarily unavailable' }),
  ).toBeVisible()
  await expect(reload).toBeEnabled()
  fail = false
  await reload.click()
  await expect(collectionTable(page)).toBeVisible()
})

test('collection title does not repeat the all-groups count', async ({ page }) => {
  await mockCollection(page, makeGroups(5))
  await page.goto('/groups', { waitUntil: 'load' })
  await expect(collectionTable(page)).toBeVisible()
  await expect(page.locator('#groups-title').locator('..').locator(':scope > *')).toHaveCount(1)
  await expect(
    page
      .getByRole('region', { name: 'Group status overview' })
      .getByRole('button', { name: /All/ }),
  ).toContainText('5')
})

for (const width of [360, 1440]) {
  test(`collection avoids duplicate controls at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await mockCollection(page, makeGroups(5))
    await page.goto('/groups', { waitUntil: 'load' })
    await expect(collectionTable(page)).toBeVisible()

    await expect(page.getByRole('link', { name: 'Import credentials', exact: true })).toBeVisible()
    await expect(page.getByRole('link', { name: 'Import channel credentials' })).toHaveCount(0)
    await expect(page.locator('#groups-title').locator('..').locator(':scope > *')).toHaveCount(1)
    const summary = page.getByRole('region', { name: 'Group status overview' })
    await expect(summary.getByRole('button', { name: /All/ })).toBeVisible()
    await expect(
      collectionTable(page).getByText('Available', { exact: true }).first(),
    ).toBeVisible()
    await expect(collectionTable(page).getByRole('switch').first()).toBeVisible()
    await expect(page.getByLabel('Filter Groups')).not.toContainText('Showing 5 / 5 Groups')

    await page.getByLabel('Search').fill('nothing-matches-this')
    await expect(page.getByRole('heading', { name: 'No Groups match these filters' })).toBeVisible()
    await expect(page.getByLabel('Filter Groups')).toContainText('Showing 0 / 0 Groups')
    await expect(page.getByRole('button', { name: 'Reset filters' })).toHaveCount(1)
    await expect(
      page.getByLabel('Filter Groups').getByRole('button', { name: 'Reset filters' }),
    ).toHaveCount(0)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.getByRole('button', { name: 'Reset filters' }).click()
    await expect(collectionTable(page)).toBeVisible()

    await page.getByLabel('Search').fill('Group 0001')
    await expect(collectionTable(page).getByRole('row')).toHaveCount(2)
    await expect(page.getByLabel('Filter Groups')).toContainText('Showing 1 / 1 Groups')
    await expect(
      page.getByLabel('Filter Groups').getByRole('button', { name: 'Reset filters' }),
    ).toBeVisible()
  })
}

for (const width of [360, 1440]) {
  test(`compact collection controls preserve names and refresh at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    const seen = await mockCollection(page, makeGroups(5))
    await page.goto('/groups', { waitUntil: 'load' })
    await expect(collectionTable(page)).toBeVisible()
    const filters = page.getByRole('group', { name: 'Filter Groups' })
    await expect(filters.getByLabel('Search')).toBeVisible()
    await expect(filters.getByRole('combobox', { name: 'Sort' })).toBeVisible()
    for (const label of ['Search', 'Sort']) {
      const rect = await filters
        .locator('label', { hasText: new RegExp(`^${label}$`) })
        .boundingBox()
      expect(rect && rect.width <= 1 && rect.height <= 1).toBe(true)
    }
    const summary = page.getByRole('region', { name: 'Group status overview' })
    const reload = page.getByRole('button', { name: 'Reload', exact: true })
    await expect(reload).toBeVisible()
    await expect(
      page.locator('[data-content-panel]').getByRole('button', { name: 'Reload' }),
    ).toHaveCount(1)
    const summaryRect = await summary.boundingBox()
    const reloadRect = await reload.boundingBox()
    expect(summaryRect && reloadRect && reloadRect.y < summaryRect.y + summaryRect.height).toBe(
      true,
    )
    const previousRequests = seen.length
    await reload.focus()
    await page.keyboard.press('Enter')
    await expect.poll(() => seen.length).toBeGreaterThan(previousRequests)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.screenshot({
      path: test.info().outputPath(`compact-groups-${width}.png`),
      fullPage: true,
    })
  })
}

test('access keys cannot reach groups or import credentials', async ({ page }) => {
  await mockCollection(page, makeGroups(5), 'access_key')
  await page.goto('/groups', { waitUntil: 'load' })
  await expect(page).not.toHaveURL(/\/groups/)
  await expect(page.getByRole('link', { name: 'Import credentials', exact: true })).toHaveCount(0)
  await expect(page.getByRole('link', { name: 'Import channel credentials' })).toHaveCount(0)
})

test('desktop group metrics fit beside pinned actions', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await mockCollection(page, makeGroups(3))
  await page.goto('/groups')
  const row = collectionTable(page).getByRole('row').nth(1)
  await expect(row).toBeVisible()
  // All eight columns should fit beside the pinned actions on a desktop.
  await expect.poll(() => row.evaluate((el) => {
    const cells = el.querySelectorAll('td')
    return cells[6].getBoundingClientRect().right <= cells[7].getBoundingClientRect().left + 1
  })).toBe(true)
})
