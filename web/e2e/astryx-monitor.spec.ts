import { expect, test, type Page, type Route } from '@playwright/test'

// Monitor-domain coverage for the Astryx entry. /monitor is the usage & cost
// surface behind a canonical filter query; access_key principals get the
// scoped usage view and must not issue the admin-only /api/health call.

const now = 1730000000000
const hourMs = 3_600_000

function usageAggregate(overrides: Record<string, unknown> = {}) {
  // The strict projector requires success+failure === request_count and
  // total_tokens === sum(token parts) — keep the fixture honest by default.
  return {
    request_count: 0,
    success_count: 0,
    failure_count: 0,
    uncached_input_tokens: 0,
    cache_read_tokens: 0,
    cache_write_5m_tokens: 0,
    cache_write_1h_tokens: 0,
    cache_write_unknown_tokens: 0,
    output_tokens: 0,
    success_output_tokens: 0,
    success_duration_ms_total: 0,
    success_efficiency_sample_count: 0,
    total_tokens: 0,
    duration_ms_total: 0,
    duration_sample_count: 0,
    first_response_ms_total: 0,
    first_response_sample_count: 0,
    usage_missing_count: 0,
    partial_count: 0,
    unpriced_request_count: 0,
    pricing_partial_count: 0,
    estimated_cost_nano_usd: '0',
    ...overrides,
  }
}

// 24h contract: 24 UTC-aligned hourly buckets, observed_at inside the last one.
function usagePayload(options: { scope?: 'admin' | 'access_key'; thinkingTokens?: boolean } = {}) {
  const scope = options.scope ?? 'admin'
  const tokenScale = options.thinkingTokens ? 30_000 : 1
  const to = Math.ceil((now + 1) / hourMs) * hourMs
  const from = to - 24 * hourMs
  const summary = usageAggregate({
    request_count: 4,
    success_count: 3,
    failure_count: 1,
    uncached_input_tokens: 1000 * tokenScale,
    cache_read_tokens: 200 * tokenScale,
    output_tokens: 800 * tokenScale,
    total_tokens: 2000 * tokenScale,
    duration_ms_total: 4000,
    duration_sample_count: 4,
    first_response_ms_total: 1200,
    first_response_sample_count: 4,
    estimated_cost_nano_usd: '1500000000',
  })
  const series = Array.from({ length: 24 }, (_, index) =>
    index === 20
      ? {
          ...summary,
          bucket_start_ms: from + index * hourMs,
          bucket_end_ms: from + (index + 1) * hourMs,
        }
      : {
          ...usageAggregate(),
          bucket_start_ms: from + index * hourMs,
          bucket_end_ms: from + (index + 1) * hourMs,
        },
  )
  const distItem = (identity: Record<string, unknown>) => ({
    ...identity,
    request_count: 4,
    total_tokens: 2000 * tokenScale,
    estimated_cost_nano_usd: '1500000000',
  })
  const distribution = (dimension: string, metric: string, item: Record<string, unknown>) => ({
    dimension,
    metric,
    items: [item],
    other: null,
  })
  const breakdownRow = (model: string) => ({
    model,
    client_model: model === 'gpt-4o' ? 'request-alias' : null,
    ...(options.thinkingTokens ? { thinking_tokens: model === 'gpt-4o' ? 2_486_320 : 0 } : {}),
    ...(scope === 'admin' ? { group_id: 1, channel_id: 'openai' } : {}),
    ...usageAggregate({
      request_count: 2,
      success_count: model === 'gpt-4o' ? 1 : 2,
      failure_count: model === 'gpt-4o' ? 1 : 0,
      uncached_input_tokens: 500 * tokenScale,
      cache_read_tokens: 500 * tokenScale,
      cache_write_5m_tokens: 1000 * tokenScale,
      output_tokens: 500 * tokenScale,
      success_output_tokens: 500,
      success_duration_ms_total: 10000,
      success_efficiency_sample_count: model === 'gpt-4o' ? 1 : 0,
      total_tokens: 2500 * tokenScale,
      estimated_cost_nano_usd: '750000000',
    }),
    attempt_count: 2,
    attempt_failure_count: 0,
    normal_attempt_count: 2,
    slow_attempt_count: 0,
    faulty_attempt_count: 0,
    history: [
      {
        bucket_start_ms: from + 20 * hourMs,
        bucket_end_ms: from + 21 * hourMs,
        request_count: 2,
        success_count: model === 'gpt-4o' ? 1 : 2,
      },
    ],
  })
  return {
    range: '24h',
    granularity: 'hour',
    bucket_width_ms: hourMs,
    from_ms: from,
    to_ms: to,
    observed_at_ms: now,
    summary,
    series,
    distributions: {
      model: {
        requests: distribution('model', 'requests', distItem({ model: 'gpt-4o' })),
        tokens: distribution('model', 'tokens', distItem({ model: 'gpt-4o' })),
        cost: distribution('model', 'cost', distItem({ model: 'gpt-4o' })),
      },
      group:
        scope === 'admin'
          ? {
              requests: distribution('group', 'requests', distItem({ group_id: 1 })),
              tokens: distribution('group', 'tokens', distItem({ group_id: 1 })),
              cost: distribution('group', 'cost', distItem({ group_id: 1 })),
            }
          : undefined,
      access_key:
        scope === 'admin'
          ? {
              requests: distribution('access_key', 'requests', distItem({ access_key_id: 1 })),
              tokens: distribution('access_key', 'tokens', distItem({ access_key_id: 1 })),
              cost: distribution('access_key', 'cost', distItem({ access_key_id: 1 })),
            }
          : undefined,
    },
    collection_health: {
      scope: scope === 'admin' ? 'current_process' : 'access_key',
      dropped_total: 0,
      write_failure_total: 0,
      last_write_failure_at_ms: null,
    },
    affinity_comparison: [],
    affinity_detail_retained: true,
    breakdown: {
      scope,
      rows: [breakdownRow('gpt-4o'), breakdownRow('gpt-4o-mini')],
      total: summary,
      attempt_total: {
        attempt_count: 4,
        attempt_failure_count: 0,
        normal_attempt_count: 4,
        slow_attempt_count: 0,
        faulty_attempt_count: 0,
      },
      pagination: { page: 1, page_size: 20, total_items: 2, total_pages: 1 },
    },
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

interface MonitorRequests {
  usageQueries: URLSearchParams[]
  healthCalls: number
  inspectCalls: number
}

async function mockMonitor(
  page: Page,
  options: { principalType?: 'admin' | 'access_key'; thinkingTokens?: boolean } = {},
): Promise<MonitorRequests> {
  const principalType = options.principalType ?? 'admin'
  const requests: MonitorRequests = { usageQueries: [], healthCalls: 0, inspectCalls: 0 }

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
    if (path === '/api/health') {
      requests.healthCalls += 1
      await fulfill({})
      return
    }
    if (path === '/api/route/inspect') {
      requests.inspectCalls += 1
      await fulfill({})
      return
    }
    if (path === '/api/usage') {
      requests.usageQueries.push(url.searchParams)
      await fulfill(
        usagePayload({
          scope: principalType === 'access_key' ? 'access_key' : 'admin',
          thinkingTokens: options.thinkingTokens,
        }),
      )
      return
    }
    if (path === '/api/groups/options') {
      await fulfill([prodGroupOption])
      return
    }
    if (path === '/api/channels') {
      await fulfill({ items: [openaiChannel], total: 1 })
      return
    }
    if (path === '/api/access-keys/options') {
      await fulfill([{ id: 1, name: 'prod key', status: 'active' }])
      return
    }
    await fulfill({})
  })
  return requests
}

async function expectAstryxDocument(page: Page): Promise<void> {
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible()
}

for (const width of [390, 1440]) {
  test(`request history is responsive and keyboard accessible at ${width}px`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 })
    await mockMonitor(page)
    await page.goto('/monitor')
    const table = page.getByRole('table')
    const historyCard = table.getByTestId('usage-history').first()
    const history = historyCard.getByRole('button')
    await expect(history).toHaveAccessibleName(/Request success history: gpt-4o/)
    await expect(history.locator('[role="img"][aria-label]')).toHaveCount(24)
    await history.focus()
    await page.keyboard.press('Enter')
    await expect(history).toHaveAttribute('aria-expanded', 'true')
    await expect(historyCard.locator('li')).toHaveCount(24)
    await expect(historyCard).toContainText('1 of 2 successful')
    await expect(historyCard).toContainText('No requests')
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await page.screenshot({ path: testInfo.outputPath(`request-history-${width}.png`) })
  })
}

test('request history opens with newest bucket first while bars remain oldest to newest', async ({
  page,
}) => {
  await mockMonitor(page)
  await page.route('**/api/usage?**', async (route) => {
    const payload = usagePayload()
    const point = payload.breakdown.rows[0].history[0]
    point.bucket_start_ms = payload.to_ms - hourMs
    point.bucket_end_ms = payload.to_ms
    await route.fulfill({ json: { code: 0, message: 'ok', data: payload } })
  })
  await page.goto('/monitor')
  const history = page.getByRole('table').getByTestId('usage-history').first()
  const trigger = history.getByRole('button')
  const bars = trigger.locator('[role="img"][aria-label]')
  const newestLabel = await bars.last().getAttribute('aria-label')
  const oldestLabel = await bars.first().getAttribute('aria-label')
  await trigger.click()
  const items = history.locator('li')
  await expect(items.first()).toHaveText(newestLabel!)
  await expect(items.last()).toHaveText(oldestLabel!)
  await expect(items.first()).toContainText('1 of 2 successful · 50%')
  const visible = await items.first().evaluate((item) => {
    const list = item.parentElement!.getBoundingClientRect()
    const box = item.getBoundingClientRect()
    return box.top >= list.top && box.bottom <= list.bottom
  })
  expect(visible).toBe(true)
})

test('request history names distinguish matching upstream models and dimensions', async ({
  page,
}) => {
  await mockMonitor(page)
  await page.route('**/api/usage?**', async (route) => {
    const payload = usagePayload()
    const row = payload.breakdown.rows[0]
    payload.breakdown.rows = [
      row,
      { ...row, client_model: 'other-alias' },
      { ...row, group_id: 2 },
      { ...row, channel_id: 'other_channel' },
    ]
    payload.breakdown.pagination.total_items = 4
    await route.fulfill({ json: { code: 0, message: 'ok', data: payload } })
  })
  await page.goto('/monitor')
  const summaries = page.getByRole('table').getByTestId('usage-history').getByRole('button')
  await expect(summaries).toHaveCount(4)
  const names = await summaries.evaluateAll((elements) =>
    elements.map(
      (el) => el.querySelector('[aria-hidden="true"]')?.previousElementSibling?.textContent?.trim() ?? '',
    ),
  )
  expect(new Set(names).size).toBe(4)
  for (let index = 0; index < names.length; index++) {
    await expect(summaries.nth(index)).toHaveAccessibleName(names[index]!)
  }
  expect(names[0]).toContain('request-alias')
  expect(names[1]).toContain('other-alias')
  expect(names[2]).toContain('2')
  expect(names[3]).toContain('other_channel')
})

for (const width of [320, 390]) {
  test(`request history details are readable within the ${width}px viewport`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await mockMonitor(page)
    await page.goto('/monitor')
    const history = page.getByRole('table').getByTestId('usage-history').first()
    await history.getByRole('button').click()
    const list = history.locator('ul')
    await list.scrollIntoViewIfNeeded()
    const geometry = await list.evaluate((element) => {
      const box = element.getBoundingClientRect()
      return {
        width: box.width,
        left: box.left,
        right: box.right,
        scrollWidth: element.scrollWidth,
        clientWidth: element.clientWidth,
      }
    })
    expect(geometry.width).toBeGreaterThanOrEqual(160)
    expect(geometry.left).toBeGreaterThanOrEqual(0)
    expect(geometry.right).toBeLessThanOrEqual(width)
    expect(geometry.scrollWidth).toBeLessThanOrEqual(geometry.clientWidth)
  })
}

test('attempt-only rows show empty history rather than an empty report', async ({ page }) => {
  await mockMonitor(page)
  await page.route('**/api/usage?**', async (route) => {
    const payload = usagePayload()
    payload.summary = usageAggregate()
    payload.series = []
    for (const group of Object.values(payload.distributions)) {
      if (group) for (const distribution of Object.values(group)) distribution.items = []
    }
    payload.breakdown.rows = [
      {
        ...payload.breakdown.rows[0],
        ...usageAggregate(),
        history: [],
        attempt_count: 1,
        normal_attempt_count: 1,
      },
    ]
    payload.breakdown.total = usageAggregate()
    payload.breakdown.attempt_total = {
      attempt_count: 1,
      attempt_failure_count: 0,
      normal_attempt_count: 1,
      slow_attempt_count: 0,
      faulty_attempt_count: 0,
    }
    payload.breakdown.pagination = { page: 1, page_size: 20, total_items: 1, total_pages: 1 }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data: payload }),
    })
  })
  await page.goto('/monitor')
  const history = page.getByRole('table').getByTestId('usage-history').first()
  await history.getByRole('button').focus()
  await page.keyboard.press('Enter')
  await expect(history.locator('li')).toHaveCount(24)
  await expect(history.locator('li').first()).toContainText('No requests')
  await expect(history).not.toContainText('successful')
})

test('failed requests remain visible as failures in history', async ({ page }) => {
  await mockMonitor(page)
  await page.route('**/api/usage?**', async (route) => {
    const payload = usagePayload()
    payload.summary.success_count = 2
    payload.summary.failure_count = 2
    const row = payload.breakdown.rows[0]
    row.success_count = 0
    row.failure_count = 2
    row.success_efficiency_sample_count = 0
    row.history[0].success_count = 0
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data: payload }),
    })
  })
  await page.goto('/monitor')
  const history = page.getByRole('table').getByTestId('usage-history').first()
  await history.getByRole('button').focus()
  await page.keyboard.press('Enter')
  await expect(history).toContainText('0 of 2 successful · 0%')
})

for (const width of [390, 1440]) {
  test(`usage breakdown header has balanced vertical spacing at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await mockMonitor(page)
    await page.goto('/monitor')
    const table = page.getByRole('table')
    const headers = table.getByRole('columnheader')
    await expect(headers.first()).toBeVisible()
    const metrics = await headers.evaluateAll((cells) =>
      cells.map((cell) => {
        const style = getComputedStyle(cell)
        return {
          top: parseFloat(style.paddingTop),
          bottom: parseFloat(style.paddingBottom),
          alignment: style.verticalAlign,
        }
      }),
    )
    for (const cell of metrics) {
      expect(cell.top).toBeGreaterThanOrEqual(4)
      expect(cell.top).toBe(cell.bottom)
      expect(cell.alignment).toBe('middle')
    }
    await expect(headers.first()).toHaveAttribute('scope', 'col')
    await expect(table.getByRole('button', { name: 'Upstream model' })).toBeVisible()
    await headers
      .first()
      .evaluate((cell) => cell.append(document.createElement('br'), 'Second line'))
    const delta = await headers.nth(1).evaluate((cell) => {
      const box = cell.getBoundingClientRect()
      const button = cell.querySelector('button')!.getBoundingClientRect()
      return button.top + button.height / 2 - (box.top + box.height / 2)
    })
    expect(Math.abs(delta)).toBeLessThanOrEqual(1)
  })
}

test('canonicalizes the bare query to the usage filters and renders the page', async ({ page }) => {
  await mockMonitor(page)
  await page.goto('/monitor?tab=bogus&junk=1', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page).toHaveURL(/\/monitor\?range=\w+$/)

  await expect(page.getByRole('heading', { name: 'Monitor', exact: true })).toBeVisible()
  // Only the usage views remain; the retired monitor navigation must not return.
  await expect(page.getByRole('tablist')).toHaveCount(1)
  await expect(page.getByRole('tab')).toHaveCount(2)
  await expect(page.getByRole('tab', { selected: true })).toHaveAccessibleName('Usage details')
  await expect(page.getByRole('tab', { selected: false })).toHaveAccessibleName('Cache & affinity')
  await expect(page.getByRole('table')).toBeVisible()
})

test('usage renders the breakdown without a redundant heading', async ({ page }) => {
  const requests = await mockMonitor(page)
  await page.goto('/monitor', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page).toHaveURL(/\/monitor\?range=24h$/)

  await expect(page.getByRole('heading', { name: 'Model and route breakdown' })).toHaveCount(0)
  await expect(page.getByText('gpt-4o-mini', { exact: true })).toBeVisible()
  const table = page.getByRole('table')
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/monitor-desktop.png`,
      fullPage: true,
    })
  const panel = page.locator('[data-content-panel]').filter({ has: table })
  await expect(panel).toHaveCount(1)
  await expect(panel).toHaveCSS('border-top-width', '1px')
  await expect(panel.getByRole('combobox', { name: 'Range' })).toHaveCount(0)
  await expect(table.getByRole('columnheader', { name: 'Request model' })).toBeVisible()
  await expect(table.getByText('request-alias', { exact: true })).toBeVisible()
  await expect(table.getByText('Unknown', { exact: true })).toBeVisible()
  await expect(table.getByRole('columnheader', { name: 'Cache rate' })).toBeVisible()
  await expect(table.getByRole('columnheader', { name: 'Token efficiency' })).toBeVisible()
  await expect(table.getByRole('columnheader', { name: 'Uncached input' })).toHaveCount(0)
  await expect(table.getByRole('columnheader', { name: 'Cache read' })).toHaveCount(0)
  await expect(table.getByRole('columnheader', { name: 'Output', exact: true })).toHaveCount(0)
  await expect(table.getByRole('columnheader', { name: /Thinking tokens/ })).toHaveCount(0)
  await expect(table.locator('tfoot')).toHaveCount(0)
  await expect(table.getByRole('link', { name: 'prod' }).first()).toHaveAttribute(
    'href',
    '/groups/1',
  )
  await expect(table.locator('tbody tr').first()).toContainText('50%')
  await expect(table.locator('tbody tr').first()).toContainText('—')
  const firstRow = table.locator('tbody tr').first()
  const cacheRate = firstRow.locator('td').nth(12)
  const tokenEfficiency = firstRow.locator('td').nth(13)
  await expect(cacheRate).toHaveText('50%')
  await expect(tokenEfficiency).toHaveText('50 /s')
  await expect(table.locator('tbody tr').nth(1).locator('td').nth(13)).toHaveText('—')
  const numericPadding = await cacheRate.evaluate((cell) => {
    const style = getComputedStyle(cell)
    return [style.paddingLeft, style.paddingRight]
  })
  expect(numericPadding[0]).toBe(numericPadding[1])
  await expect(table.getByRole('link', { name: 'prod' }).first()).toHaveAttribute(
    'href',
    '/groups/1',
  )
  // The request carried the canonical filter params.
  expect(requests.usageQueries.at(-1)?.get('range')).toBe('24h')
})

test('monitor shows thinking tokens before total without counting them twice', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  await mockMonitor(page, { thinkingTokens: true })
  await page.setViewportSize({ width: 1740, height: 720 })
  await page.goto('/monitor', { waitUntil: 'load' })
  const table = page.getByRole('table')
  await expect(table.locator('tbody tr').first()).toBeVisible()

  const headers = await table.locator('thead th').allTextContents()
  const thinkingColumn = headers.indexOf('思考 Token')
  expect(thinkingColumn).toBeGreaterThan(0)
  expect(headers.slice(thinkingColumn - 1, thinkingColumn + 2)).toEqual([
    'Token 效率',
    '思考 Token',
    'Token 总数',
  ])

  const firstRowCells = table.locator('tbody tr').first().locator('td')
  await expect(firstRowCells.nth(thinkingColumn)).toContainText('2.5M')
  await expect(firstRowCells.nth(thinkingColumn + 1)).toContainText('75M')
  const secondRowCells = table.locator('tbody tr').nth(1).locator('td')
  await expect(secondRowCells.nth(thinkingColumn)).toContainText('0')
  await expect(secondRowCells.nth(thinkingColumn + 1)).toContainText('75M')
  await expect(table.getByRole('columnheader', { name: '思考 Token' })).toBeVisible()

  const screenshots = process.env.UI_SCREENSHOTS
  if (screenshots)
    await page.screenshot({ path: `${screenshots}/gpt-load-thinking-large-monitor.png` })
})

test('breakdown aligns headers with values and gives long sortable labels room', async ({
  page,
}) => {
  await mockMonitor(page)
  await page.goto('/monitor')
  const table = page.getByRole('table')
  await expect(table.locator('tbody tr').first()).toBeVisible()

  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 })

    const columns = await table.evaluate((element) => {
      const headers = [...element.querySelectorAll('thead th')]
      const cells = [...element.querySelectorAll('tbody tr:first-child td')]
      return headers.map((header, index) => {
        const cell = cells[index]
        const range = document.createRange()
        range.selectNodeContents(header)
        const style = getComputedStyle(header)
        return {
          headerAlign: style.textAlign,
          cellAlign: getComputedStyle(cell).textAlign,
          fontSize: style.fontSize,
          labelWidth: range.getBoundingClientRect().width,
          availableWidth:
            header.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
        }
      })
    })
    expect(columns).toHaveLength(16)
    const normalizeAlign = (v: string) => (v === 'start' ? 'left' : v === 'end' ? 'right' : v)
    for (const [index, column] of columns.entries()) {
      const alignment = index < 4 ? 'left' : 'right'
      expect(normalizeAlign(column.headerAlign)).toBe(alignment)
      expect(normalizeAlign(column.cellAlign)).toBe(alignment)
      expect(column.fontSize).toBe('11.5px')
    }
    const scrolled = await table.evaluate((el) => {
      let node: HTMLElement | null = el.parentElement
      while (
        node &&
        !(
          /(auto|scroll)/.test(getComputedStyle(node).overflowX) &&
          node.scrollWidth > node.clientWidth
        )
      ) {
        node = node.parentElement
      }
      if (!node) return { scrollable: false, scrollLeft: 0 }
      node.scrollLeft = 40
      return { scrollable: node.scrollWidth > node.clientWidth, scrollLeft: node.scrollLeft }
    })
    if (width === 390) {
      expect(scrolled.scrollable).toBe(true)
      expect(scrolled.scrollLeft).toBeGreaterThan(0)
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  }
})

for (const locale of ['zh-CN', 'en-US']) {
  test(`translated breakdown headings and active sort fit at desktop and mobile widths (${locale})`, async ({
    page,
  }) => {
    await page.addInitScript((value) => localStorage.setItem('gpt-load.locale', value), locale)
    await mockMonitor(page)
    await page.goto('/monitor')
    const table = page.getByRole('table')
    await expect(table.locator('tbody tr').first()).toBeVisible()
    const header = table.locator('thead th').nth(10)
    await header.getByRole('button').click()
    await expect(header).toHaveAttribute('aria-sort', 'descending')

    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 })
      const geometry = await table.locator('thead th').evaluateAll((headers) =>
        headers.map((cell) => {
          const range = document.createRange()
          range.selectNodeContents(cell)
          const style = getComputedStyle(cell)
          return {
            text: range.getBoundingClientRect().width,
            available:
              cell.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
            size: style.fontSize,
          }
        }),
      )
      expect(geometry).toHaveLength(16)
      for (const cell of geometry) {
        expect(cell.size).toBe('11.5px')
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      )
    }
  })
}

test('usage results stay contained on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await mockMonitor(page)
  await page.goto('/monitor')
  const table = page.getByRole('table')
  await expect(table).toBeVisible()
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/monitor-mobile.png`,
      fullPage: true,
    })
  await expect(page.locator('[data-content-panel]').filter({ has: table })).toHaveCount(1)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.evaluate(() => localStorage.setItem('gpt-load.theme', 'dark'))
  await page.reload()
  await expect(table).toBeVisible()
  await expect(page.locator('[data-content-panel]').filter({ has: table })).toHaveCSS(
    'background-color',
    'rgb(23, 27, 32)',
  )
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({
      path: `${process.env.UI_SCREENSHOTS}/monitor-mobile-dark.png`,
      fullPage: true,
    })
})

test('request model sorts both views and preserves the applied group', async ({ page }) => {
  await mockMonitor(page)
  const outcome = {
    sample_count: 1,
    retried_count: 0,
    priced_sample_count: 1,
    uncached_input_tokens: 25,
    cache_read_tokens: 75,
    cache_write_5m_tokens: 0,
    cache_write_1h_tokens: 0,
    cache_write_unknown_tokens: 0,
    output_tokens: 20,
    normalized_input_tokens: 100,
    estimated_cost_nano_usd: '0',
    cache_read_share_basis_points: 7500,
    request_first_response_sample_count: 1,
    request_first_response_label: '',
    request_first_response_p50_ms: 2687,
    request_first_response_p95_ms: 2687,
    final_attempt_first_response_count: 1,
    final_attempt_first_response_label: '',
    final_attempt_first_response_p50_ms: 2260,
    final_attempt_first_response_p95_ms: 2260,
    cache_net_savings_nano_usd: null,
  }
  await page.route('**/api/usage?**', async (route) => {
    const affinity_comparison = ['worker', 'leader'].map((client_model) => ({
      client_model,
      channel_id: 'openai',
      upstream_model: 'gpt-4o',
      protocol: 'openai',
      operation: 'chat',
      stream: true,
      hit_count: 1,
      miss_count: 1,
      fallback_count: 1,
      hit: outcome,
      fallback: outcome,
      miss: { ...outcome, cache_read_share_basis_points: 1250 },
      routing_reuse_rate_basis_points: 5000,
      routing_bypass_rate_basis_points: null,
      cache_read_delta_basis_points: 6250,
    }))
    await route.fulfill({
      json: { code: 0, message: 'ok', data: { ...usagePayload(), affinity_comparison } },
    })
  })
  await page.goto('/monitor?range=24h&group_id=1&breakdown_page=2')
  const header = page.getByRole('columnheader', { name: 'Request model' })
  const button = header.getByRole('button')
  await expect(button).toBeVisible({ timeout: 4000 })
  for (const direction of ['asc', 'desc']) {
    const request = page.waitForRequest((req) => {
      const u = new URL(req.url())
      return (
        u.pathname === '/api/usage' &&
        u.searchParams.get('breakdown_sort') === 'client_model' &&
        u.searchParams.get('breakdown_sort_direction') === direction
      )
    })
    await button.click()
    const params = new URL((await request).url()).searchParams
    expect(params.get('breakdown_page') ?? '1').toBe('1')
    expect(params.get('group_id')).toBe('1')
    await expect(header).toHaveAttribute(
      'aria-sort',
      direction === 'asc' ? 'ascending' : 'descending',
    )
  }
  await page.getByRole('tab', { name: 'Cache & affinity' }).click()
  const affinityPanel = page.getByRole('tabpanel', { name: 'Cache & affinity' })
  await expect(affinityPanel).toContainText('prod')
  const table = affinityPanel.getByRole('table')
  await expect(table).toContainText('+62.5 pp')
  await expect(table).toContainText('2.69 s')
  await expect(table).toContainText('12.5%')
  const names = table.locator('tbody td:first-child')
  await button.click()
  await expect(names).toHaveText(['leader', 'worker'])
  await button.click()
  await expect(names).toHaveText(['worker', 'leader'])
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({ path: `${process.env.UI_SCREENSHOTS}/affinity.png` })
  await page.setViewportSize({ width: 390, height: 844 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({ path: `${process.env.UI_SCREENSHOTS}/mobile.png` })
  const left = await header.evaluate((th) => th.getBoundingClientRect().left)
  await table.evaluate((el) => {
    let node: HTMLElement | null = el.parentElement
    while (
      node &&
      !(
        /(auto|scroll)/.test(getComputedStyle(node).overflowX) &&
        node.scrollWidth > node.clientWidth
      )
    ) {
      node = node.parentElement
    }
    if (node) node.scrollLeft = node.scrollWidth
  })
  await expect(table.getByRole('columnheader').last()).toBeInViewport()
  expect(await header.evaluate((th) => th.getBoundingClientRect().left)).toBeCloseTo(left)
  await page.getByRole('tab', { name: 'Usage details' }).click()
  if (process.env.UI_SCREENSHOTS)
    await page.screenshot({ path: `${process.env.UI_SCREENSHOTS}/details-mobile.png` })
  await expect(header).toHaveAttribute('aria-sort', 'descending')
  await expect(page).toHaveURL(/group_id=1/)
})

test('breakdown headers sort descending first and toggle ascending', async ({ page }) => {
  const requests = await mockMonitor(page)
  await page.goto('/monitor?range=24h&breakdown_page=2')
  const table = page.getByRole('table')
  await expect(table).toBeVisible()
  for (const [name, key] of [
    ['Upstream model', 'model'],
    ['Group', 'group'],
    ['Attempts', 'attempt_count'],
    ['Attempt failures', 'attempt_failure_count'],
    ['Normal attempts', 'normal_attempt_count'],
    ['Slow attempts', 'slow_attempt_count'],
    ['Faulty attempts', 'faulty_attempt_count'],
    ['Success rate', 'success_rate'],
    ['Average request duration', 'average_duration_ms'],
    ['Average request first response', 'average_first_response_ms'],
    ['Cache rate', 'cache_rate'],
    ['Token efficiency', 'token_efficiency'],
    ['Total tokens', 'total_tokens'],
  ]) {
    const header = table.getByRole('columnheader', { name, exact: true })
    await header.getByRole('button').click()
    const firstDirection = 'desc'
    await expect(header).toHaveAttribute('aria-sort', 'descending')
    await expect.poll(() => requests.usageQueries.at(-1)?.get('breakdown_sort')).toBe(key)
    await expect
      .poll(() => requests.usageQueries.at(-1)?.get('breakdown_sort_direction'))
      .toBe(firstDirection)
    expect(requests.usageQueries.at(-1)?.get('breakdown_page') ?? '1').toBe('1')
    await header.getByRole('button').click()
    const secondDirection = 'asc'
    await expect(header).toHaveAttribute('aria-sort', 'ascending')
    await expect
      .poll(() => requests.usageQueries.at(-1)?.get('breakdown_sort_direction'))
      .toBe(secondDirection)
  }
})

test('usage range selector applies through the filter bar', async ({ page }) => {
  const requests = await mockMonitor(page)
  await page.goto('/monitor?range=24h', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page.getByRole('table')).toBeVisible()

  // The bar holds the Range Selector as a draft; Apply commits the query.
  await page.getByRole('combobox', { name: 'Range' }).click()
  await page.getByRole('option', { name: '7 days' }).click()
  await page.getByRole('button', { name: 'Apply' }).click()
  await expect(page).toHaveURL(/\/monitor\?range=7d$/)
  await expect.poll(() => requests.usageQueries.at(-1)?.get('range')).toBe('7d')
})

test('refresh sits with usage filters and refreshes the report at desktop and mobile widths', async ({
  page,
}) => {
  const requests = await mockMonitor(page)
  await page.goto('/monitor?range=24h')
  const bar = page.getByRole('form', { name: 'Usage report filters' })
  await expect(page.getByRole('table')).toBeVisible()
  const refresh = bar.getByRole('button', { name: 'Refresh' })
  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await expect(refresh).toBeVisible()
    if (width <= 390) {
      const actions = await Promise.all(
        ['Apply', 'Reset', 'Refresh'].map(async (name) =>
          bar.getByRole('button', { name }).boundingBox(),
        ),
      )
      expect(actions.map((box) => box?.y)).toEqual([actions[0]?.y, actions[0]?.y, actions[0]?.y])
      for (const name of ['Apply', 'Reset', 'Refresh']) {
        expect(
          await bar.getByRole('button', { name }).evaluate((button, name) => {
            const label = [...button.querySelectorAll('span')].find(
              (span) => span.textContent === name,
            )
            return !label || label.scrollWidth <= label.clientWidth
          }, name),
        ).toBe(true)
      }
    }
    const count = requests.usageQueries.length
    await refresh.click()
    await expect.poll(() => requests.usageQueries.length).toBeGreaterThan(count)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  }
})

test('usage filter bar applies filters through the canonical query', async ({ page }) => {
  const requests = await mockMonitor(page)
  await page.goto('/monitor', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page.getByRole('table')).toBeVisible()

  const bar = page.getByRole('form', { name: 'Usage report filters' })
  await expect(bar).toBeVisible()
  await expect(page.getByRole('button', { name: 'Filter' })).not.toBeVisible()

  await bar.getByRole('button', { name: 'Group All Groups', exact: true }).click()
  await page.getByRole('option', { name: 'prod' }).click()
  await bar.getByRole('button', { name: 'Upstream model All upstream models', exact: true }).click()
  await page.getByRole('option', { name: 'gpt-4o' }).click()
  await bar.getByLabel('Request model').fill('request-alias')
  await bar.getByRole('button', { name: 'Apply' }).click()

  await expect(page).toHaveURL(/upstream_model=gpt-4o/)
  await expect(page).toHaveURL(/group_id=1/)
  await expect(page).toHaveURL(/client_model=request-alias/)
  await expect.poll(() => requests.usageQueries.at(-1)?.get('client_model')).toBe('request-alias')
  await expect(page).not.toHaveURL(/channel_id=|credential_id=|panel=/)
})

test('access_key usage hides cross-principal filter fields', async ({ page }) => {
  const requests = await mockMonitor(page, { principalType: 'access_key' })
  await page.goto('/monitor', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page.getByRole('table')).toBeVisible()

  const bar = page.getByRole('form', { name: 'Usage report filters' })
  await expect(bar).toBeVisible()
  // selfScoped: the model filter is a free-text input; the Group selector is absent.
  await expect(bar.getByLabel('Upstream model')).toBeVisible()
  await expect(bar.getByLabel('Request model')).toBeVisible()
  await expect(bar.getByRole('button', { name: 'Group', exact: true })).not.toBeVisible()
  await bar.getByLabel('Request model').fill('request-alias')
  await bar.getByRole('button', { name: 'Apply' }).click()
  await expect(page).toHaveURL(/client_model=request-alias/)
  await expect.poll(() => requests.usageQueries.at(-1)?.get('client_model')).toBe('request-alias')
})

test('access_key principal never calls /api/health or /api/route/inspect', async ({ page }) => {
  const requests = await mockMonitor(page, { principalType: 'access_key' })
  await page.goto('/monitor?tab=health&groups=expanded', { waitUntil: 'load' })
  await expectAstryxDocument(page)
  await expect(page).toHaveURL(/\/monitor\?range=\w+$/)
  expect(requests.healthCalls).toBe(0)
  expect(requests.inspectCalls).toBe(0)
})

test('monitor populated content stays within responsive page bounds', async ({
  page,
}, testInfo) => {
  await mockMonitor(page)
  await page.goto('/monitor')
  await expect(page.getByRole('table')).toBeVisible({
    timeout: 30_000,
  })
  for (const width of [390, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 })
    await expect(page.getByRole('table')).toBeVisible()
    expect(
      await page.evaluate(() =>
        Math.max(document.documentElement.scrollWidth, document.body.scrollWidth),
      ),
    ).toBeLessThanOrEqual(width)
    const clippedHeadings = await page.getByRole('columnheader').evaluateAll((headers) =>
      headers.filter((header) => Array.from(header.querySelectorAll('*')).some(
        (el) => el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1 &&
          getComputedStyle(el).textOverflow === 'ellipsis',
      )).map((header) => header.textContent),
    )
    expect(clippedHeadings).toEqual([])
    if (width === 390) {
      const cost = page.getByRole('columnheader').last()
      await cost.scrollIntoViewIfNeeded()
      await expect(cost.getByRole('button')).toBeInViewport({ ratio: 1 })
      await cost.getByRole('button').click({ trial: true, timeout: 3000 })
    }
    await page.screenshot({
      path: testInfo.outputPath('monitor-' + width + '.png'),
      fullPage: true,
    })
  }
})
