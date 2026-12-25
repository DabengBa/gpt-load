import { writeFile } from 'node:fs/promises'

import { expect, test, type Locator, type Page } from '@playwright/test'

import {
  PROVIDER_URL,
  installRequestLogDisplayRoutes,
  installRequestLogTableRoutes,
  requestIDs,
  type RequestLogDisplayRoutes,
  type RequestLogTableRoutes,
} from './fixtures/request-log-display'

// Task E: full request-log parity sweep on the Astryx entry. These cases pin
// the classic LogsTab semantics that the spike specs did not cover — row
// display affordances, route-identity actions, advanced filters, cursor
// pagination, stale-preserving errors, access-key scoping, and the legacy
// /monitor?tab=logs normalization.

test.setTimeout(90_000)

async function openLogs(page: Page, query = ''): Promise<void> {
  // `commit` returns once response headers arrive — the first cold vite
  // transform of the astryx graph outlasts the default navigation timeout.
  await page.goto(`/logs${query}`, { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({
    timeout: 60_000,
  })
  await expect(page.getByRole('region', { name: 'Request logs' })).toBeVisible()
}

const records = (page: Page) => page.getByTestId('logs-list__record')
const applyButton = (page: Page) => page.getByRole('button', { name: 'Apply', exact: true }).first()

test('logs show thinking tokens in the Token cell and usage detail', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 860 })
  await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
  const now = Date.now()
  await installRequestLogDisplayRoutes(page, (items) =>
    items.map((item) => {
      const mapped = item.request_id === requestIDs.mapped
      return {
        ...item,
        completed_at_ms: now - 60_000,
        attempt_count: mapped ? 2 : item.attempt_count,
        ...(mapped
          ? { input_tokens: '128640', output_tokens: '32768', cache_read_tokens: '126067' }
          : {}),
        thinking_tokens: mapped ? '24576' : item.request_id === requestIDs.plain ? '0' : null,
      }
    }),
  )

  await page.goto('/logs', { waitUntil: 'commit' })
  await expect(page.getByTestId('astryx-shell')).toBeVisible({ timeout: 60_000 })
  await expect(records(page)).toHaveCount(4)
  const thinking = (index: number) =>
    records(page)
      .nth(index)
      .getByTestId('logs-list__token-values')
      .getByTestId('log-thinking-tokens')
  await expect(records(page).first().getByTestId('logs-list__token-values')).toContainText(
    /128\.6K\s*\/\s*32\.8K/,
  )
  const cacheRate = records(page).first().getByTestId('logs-list__cache-rate')
  await expect(thinking(0)).toHaveText('24.6K')
  await expect(thinking(0).locator('svg')).toBeVisible()
  await expect(thinking(1)).toHaveText('0')
  await expect(thinking(2)).toHaveText('—')
  await expect(cacheRate).toHaveText('98.0%')
  await expect(cacheRate.locator('[data-log-cache-bar="hot"]')).toBeVisible()

  const screenshots = process.env.UI_SCREENSHOTS
  for (const width of [1440, 900]) {
    await page.setViewportSize({ width, height: 860 })
    const lineCounts = await records(page)
      .getByRole('cell')
      .evaluateAll((cells) =>
        cells.map((cell) => {
          const walker = document.createTreeWalker(cell, NodeFilter.SHOW_TEXT)
          const range = document.createRange()
          const centers: number[] = []
          for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            if (!node.textContent?.trim() || node.parentElement?.closest('[role="tooltip"]'))
              continue
            range.selectNodeContents(node)
            for (const rect of range.getClientRects()) {
              if (rect.width && rect.height) centers.push(rect.top + rect.height / 2)
            }
          }
          centers.sort((a, b) => a - b)
          return {
            text: cell.textContent,
            lines: centers.filter((center, i) => i === 0 || center - centers[i - 1] > 8).length,
          }
        }),
      )
    expect(
      lineCounts.filter(({ lines }) => lines > 2),
      `text lines at ${width}px`,
    ).toEqual([])
    if (screenshots && width === 1440)
      await page.screenshot({ path: `${screenshots}/gpt-load-token-icons.png` })
  }
  await page.setViewportSize({ width: 1440, height: 860 })

  await cacheRate.hover()
  await expect(page.getByRole('tooltip')).toContainText('缓存率 98.0%')

  await records(page).first().getByRole('button', { name: '查看详情' }).click()
  const usage = page.getByTestId('log-usage-chain')
  await usage.getByRole('button').first().click()
  await expect(usage.getByText('思考 Token', { exact: true })).toBeVisible()
  await expect(usage.getByText('128.6K', { exact: true })).toHaveAttribute('title', '128,640')
  await expect(usage.getByText('32.8K', { exact: true })).toHaveAttribute('title', '32,768')
  await expect(usage.getByText('24.6K', { exact: true })).toHaveAttribute('title', '24,576')
  if (screenshots) {
    await usage.scrollIntoViewIfNeeded()
    await page.screenshot({ path: `${screenshots}/gpt-load-thinking-large-log-detail.png` })
  }
})

async function tableCellPresentation(cell: Locator) {
  return cell.evaluate((element) => {
    const style = getComputedStyle(element)
    return {
      paddingBlock: style.paddingBlock,
      paddingInline: style.paddingInline,
      fontSize: style.fontSize,
      fontWeight: style.fontWeight,
      color: style.color,
      borderBottomWidth: style.borderBottomWidth,
      borderBottomColor: style.borderBottomColor,
    }
  })
}

for (const width of [1440, 900, 1920]) {
  test(`logs compact presentation matches populated groups at ${width}px`, async ({
    page,
  }, info) => {
    await page.setViewportSize({ width, height: 1100 })
    await installRequestLogDisplayRoutes(page)
    // Reuse the log fixture's auth/options; supply only the collection boundary
    // it does not expose so the reference is the real Groups Table renderer.
    await page.route('**/api/groups?*', async (route) => {
      await route.fulfill({
        contentType: 'application/json',
        body: JSON.stringify({
          code: 0,
          message: 'OK',
          data: {
            observed_at_ms: 1_700_000_000_000,
            summary: { total: 2, available: 2, unavailable: 0, disabled: 0 },
            items: [1, 2].map((id) => ({
              id,
              name: id === 1 ? 'alpha' : 'beta',
              channel_id: 'openai_compatible',
              params: {},
              provider_url: null,
              status: 'available',
              model_count: 2,
              client_model_count: 2,
              credential_configured: true,
              credential_status: 'available',
              site_info: null,
            })),
            pagination: { page: 1, page_size: 100, total_items: 2, total_pages: 1 },
          },
        }),
      })
    })
    await page.goto('/groups', { waitUntil: 'commit' })
    await expect(page.getByTestId('astryx-shell')).toBeVisible({ timeout: 60_000 })
    const groupTable = page.locator('table')
    await expect(groupTable.locator('tbody tr')).toHaveCount(2)
    if (width === 1920) {
      const columns = await groupTable
        .locator('thead th')
        .evaluateAll((headers) => headers.map((header) => header.getBoundingClientRect().width))
      // Names need more room than the short credential-health status.
      expect(columns[0]).toBeGreaterThan(columns[6])
    }
    const groupHeader = await tableCellPresentation(groupTable.locator('th').nth(1))
    const groupCell = await tableCellPresentation(groupTable.locator('tbody td').nth(1))
    const groupRow = groupTable.locator('tbody tr').first()
    await groupRow.hover()
    await expect
      .poll(() => groupRow.evaluate((row) => getComputedStyle(row).backgroundColor))
      .not.toBe('rgba(0, 0, 0, 0)')
    // Wait for the existing hover transition to settle before comparing pages.
    await groupRow.evaluate((row) =>
      Promise.all(row.getAnimations().map((animation) => animation.finished)),
    )
    const groupHover = await groupRow.evaluate((row) => getComputedStyle(row).backgroundColor)
    await openLogs(page)
    await expect(records(page)).toHaveCount(4)
    const list = page.getByTestId('logs-list')
    const logHeader = await tableCellPresentation(list.getByRole('columnheader').nth(1))
    const logCell = await tableCellPresentation(records(page).first().getByRole('cell').nth(3))
    await info.attach('computed-presentation', {
      body: JSON.stringify(
        { width, groupHeader, groupCell, groupHover, logHeader, logCell },
        null,
        2,
      ),
      contentType: 'application/json',
    })
    await page.screenshot({ path: info.outputPath(`logs-${width}.png`), fullPage: true })
    await writeFile(
      info.outputPath('computed-presentation.json'),
      JSON.stringify({ width, groupHeader, groupCell, groupHover, logHeader, logCell }, null, 2),
    )
    const headerGeometry = await list.getByRole('columnheader').evaluateAll((headers) =>
      headers.map((header) => {
        const box = header.getBoundingClientRect()
        const range = document.createRange()
        range.selectNodeContents(header)
        const text = range.getBoundingClientRect()
        const style = getComputedStyle(header)
        const contentTop = box.top + parseFloat(style.paddingTop)
        const contentBottom =
          box.bottom - parseFloat(style.paddingBottom) - parseFloat(style.borderBottomWidth)
        return {
          label: header.textContent,
          bottom: box.bottom,
          textHeight: text.height,
          contentHeight: contentBottom - contentTop,
          centerOffset: (text.top + text.bottom - contentTop - contentBottom) / 2,
        }
      }),
    )
    await writeFile(
      info.outputPath('header-geometry.json'),
      JSON.stringify(headerGeometry, null, 2),
    )
    expect(
      Math.max(...headerGeometry.map((header) => header.bottom)) -
        Math.min(...headerGeometry.map((header) => header.bottom)),
      'all header dividers share one bottom edge',
    ).toBeLessThanOrEqual(1)
    for (const header of headerGeometry) {
      expect(
        Math.abs(header.centerOffset),
        `${header.label} text remains vertically centered`,
      ).toBeLessThanOrEqual(1)
      expect(header.textHeight, `${header.label} text fits without clipping`).toBeLessThanOrEqual(
        header.contentHeight + 1,
      )
    }
    expect(logHeader).toEqual(groupHeader)
    expect(logCell).toEqual(groupCell)
    const row = records(page).first()

    await row.hover()
    await expect
      .poll(() => row.evaluate((element) => getComputedStyle(element).backgroundColor))
      .toBe(groupHover)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    expect(await list.evaluate((element) => getComputedStyle(element).overflowX)).toBe('auto')
    if (width === 900) {
      const scrolling = await list.evaluate((element) => {
        element.scrollLeft = element.scrollWidth
        return {
          left: element.scrollLeft,
          width: element.clientWidth,
          content: element.scrollWidth,
        }
      })
      expect(scrolling.content).toBeGreaterThan(scrolling.width)
      expect(scrolling.left).toBeGreaterThan(0)
    }
    await row.getByRole('button', { name: 'View details' }).click()
    await expect(page.getByRole('dialog', { name: 'Request log details' })).toBeVisible()
  })
}

for (const width of [390, 800]) {
  test(`logs populated cards preserve usability at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 1100 })
    await installRequestLogDisplayRoutes(page)
    await openLogs(page)
    await expect(records(page)).toHaveCount(4)
    await expect(records(page).first().getByText('Model / protocol', { exact: true })).toBeVisible()
    const row = records(page).first()
    const modelBox = (await row.getByTestId('logs-list__model').boundingBox())!
    for (const record of await records(page).all()) {
      await expect(record.getByTestId('logs-list__time')).toContainText(/\d{4}-\d{2}-\d{2}/)
      await expect(record.getByText('Actions', { exact: true })).toBeHidden()
      const time = (await record.getByTestId('logs-list__time').boundingBox())!
      const action = (await record.getByRole('button', { name: 'View details' }).boundingBox())!
      expect(Math.abs(time.y - action.y)).toBeLessThanOrEqual(16)
      expect(action.x + action.width).toBeLessThanOrEqual(width)
    }
    const protocolBox = (await row.getByTestId('logs-list__protocol').boundingBox())!
    expect(Math.abs(protocolBox.x - modelBox.x)).toBeLessThanOrEqual(1)
    expect(protocolBox.y).toBeGreaterThanOrEqual(modelBox.y + modelBox.height)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await page.screenshot({ path: info.outputPath(`logs-${width}.png`), fullPage: true })
    await records(page).first().getByRole('button', { name: 'View details' }).click()
    await expect(page.getByRole('dialog', { name: 'Request log details' })).toBeVisible()
  })
}

function latestLogRequest(routes: RequestLogDisplayRoutes | RequestLogTableRoutes): URL {
  const request = routes.logRequests.at(-1)
  expect(request).toBeDefined()
  return request as URL
}

test.describe('mobile log diagnostics', () => {
  test.use({ viewport: { width: 390, height: 1100 }, hasTouch: true })

  test('card fields remain readable to assistive technology', async ({ page }) => {
    await installRequestLogDisplayRoutes(page)
    await openLogs(page)
    const row = records(page).first()
    const snapshot = await row.ariaSnapshot()
    for (const label of [
      'Time',
      'Route',
      'Model / protocol',
      'Response',
      'Cost',
      'Tokens (in/out)',
    ]) {
      expect(snapshot).toContain(label)
    }
  })

  test('information buttons reveal diagnostics on touch', async ({ page }) => {
    await installRequestLogDisplayRoutes(page, (items) => [
      { ...items[0], model_consistency: 'mismatch', upstream_reported_model: 'unexpected-model' },
    ])
    await openLogs(page)
    const row = records(page).first()
    const modelHint = row.getByRole('cell').nth(2).getByRole('button').last()
    const hintBox = (await modelHint.boundingBox())!
    expect(hintBox.width).toBeGreaterThanOrEqual(44)
    expect(hintBox.height).toBeGreaterThanOrEqual(44)
    await modelHint.tap()
    await expect(page.getByRole('tooltip')).toContainText('unexpected-model')
    await page.getByTestId('logs-tab').tap({ position: { x: 1, y: 1 } })
    await expect(page.getByRole('tooltip')).toHaveCount(0)
    const cacheHint = row.getByTestId('logs-list__cache-rate')
    expect((await cacheHint.boundingBox())!.height).toBeGreaterThanOrEqual(44)
    await cacheHint.tap()
    await expect(page.getByRole('tooltip')).toContainText('Cache hit rate')
  })
})

test('list renders full rows with headers, summary, and local timestamps', async ({ page }) => {
  await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  const list = page.getByTestId('logs-list')
  await expect(records(page)).toHaveCount(4)
  // Admin surface keeps eight tracks (time + affinity merged).
  await expect(list.getByRole('columnheader')).toHaveCount(8)
  await expect(page.getByTestId('logs-result-summary')).toHaveText(
    '4 logs on this page · Newest first',
  )

  const time = records(page).first().getByTestId('logs-list__time').locator('time')
  await expect(time).toHaveAttribute('datetime', /\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/)
  await expect(time).toHaveAttribute('title', /\d{4}-\d{2}-\d{2}/)
  // Day separators only appear on rows that start a new local day.
  await expect(records(page).first().getByTestId('logs-list__time')).toContainText(/\d{4}/)
})

// Upstream f78071f8 readability semantics: protocol shows the product label
// (raw value stays in the tooltip), the credential sits on its own row under
// the group line, the cache badge shows its rate with an accessible label, and the
// timestamp tooltip carries the local timezone.
test('display parity: layered route/protocol rows and cache rate icon', async ({ page }) => {
  await installRequestLogDisplayRoutes(page, (items) => [
    { ...items[0], input_tokens: '1000', cache_read_tokens: '980' },
    ...items.slice(1),
  ])
  await openLogs(page)

  const row = records(page).first()
  await expect(row.getByTestId('logs-list__protocol')).toHaveText('Completions')
  await expect(row.getByTestId('logs-list__protocol')).toHaveAttribute('tabindex', '0')

  const group = row.getByTestId('log-route-identity__group')
  const credential = row.getByTestId('log-route-identity__credential')
  const groupBox = (await group.boundingBox())!
  const credentialBox = (await credential.boundingBox())!
  expect(credentialBox.y).toBeGreaterThanOrEqual(groupBox.y + groupBox.height)

  const time = row.getByTestId('logs-list__time').locator('time')
  await expect(time).toHaveAttribute('title', /·\s*\S+/u)
  await expect(time).toHaveAttribute('tabindex', '0')

  const cacheRate = row.getByTestId('logs-list__cache-rate')
  await expect(cacheRate).toHaveText('98.0%')
  await expect(cacheRate).toHaveAccessibleName(/Cache hit rate 98\.0%/)
})

test('list route shortcuts preserve filtering and hide unavailable links', async ({ page }) => {
  await installRequestLogDisplayRoutes(page)
  await openLogs(page)
  const first = records(page).nth(0)
  const group = first.getByTestId('log-route-identity__group-link')
  const provider = first.getByTestId('log-route-identity__provider')
  await expect(group).toHaveAttribute('href', '/groups/1')
  await expect(provider).toHaveAttribute('href', PROVIDER_URL)
  await expect(provider).toHaveAttribute('target', '_blank')
  await expect(provider).toHaveAttribute('rel', /noopener/u)
  await expect(records(page).nth(1).getByTestId('log-route-identity__provider')).toHaveCount(0)
  for (const index of [2, 3]) {
    await expect(
      records(page).nth(index).getByTestId('log-route-identity__group-link'),
    ).toHaveCount(0)
    await expect(records(page).nth(index).getByTestId('log-route-identity__provider')).toHaveCount(
      0,
    )
  }
  await group.click()
  await expect(page).toHaveURL(/\/groups\/1/u)
})

test('mobile route shortcuts remain usable with a long group name', async ({ page, context }) => {
  await page.setViewportSize({ width: 390, height: 1100 })
  await installRequestLogDisplayRoutes(page)
  await page.route('**/api/groups/options', async (route) => {
    await route.fulfill({
      json: {
        code: 0,
        message: 'OK',
        data: [
          {
            id: 1,
            name: 'alpha-very-long-group-name-repeated-for-narrow-screen-layout',
            channel_id: 'openai_compatible',
            params: {},
            provider_url: PROVIDER_URL,
            enabled: true,
            models: [],
          },
        ],
      },
    })
  })
  await context.route(`${PROVIDER_URL}/`, (route) => route.fulfill({ body: 'provider' }))
  await openLogs(page)
  const row = records(page).first()
  const group = row.getByTestId('log-route-identity__group-link')
  const provider = row.getByTestId('log-route-identity__provider')
  for (const link of [group, provider]) {
    await expect(link).toBeVisible()
    const box = (await link.boundingBox())!
    expect(box.width).toBeGreaterThanOrEqual(44)
    expect(box.height).toBeGreaterThanOrEqual(44)
    expect(box.x + box.width).toBeLessThanOrEqual(390)
  }
  const popupPromise = page.waitForEvent('popup')
  await provider.click()
  const popup = await popupPromise
  await popup.waitForLoadState()
  expect(popup.url()).toBe(`${PROVIDER_URL}/`)
  await expect(page).toHaveURL(/\/logs$/u)
  await expect(page.getByRole('dialog', { name: 'Request log details' })).toHaveCount(0)
  await popup.close()
  await group.click()
  await expect(page).toHaveURL(/\/groups\/1/u)
})

test('route identity: in-place filters plus drawer maintenance and provider links', async ({
  page,
}) => {
  const routes = await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  const groupFilters = page.locator('button[data-testid="log-route-identity__group"]')
  await expect(groupFilters).toHaveCount(3)
  await expect(groupFilters.nth(0)).toHaveAttribute('aria-label', 'Show only logs from group alpha')
  await expect(groupFilters.nth(1)).toHaveAttribute('aria-label', 'Show only logs from group beta')

  // In-place narrowing writes the URL and drives the next request.
  const before = routes.logRequests.length
  await groupFilters.first().click()
  await expect(page).toHaveURL(/group_id=1/u)
  expect(latestLogRequest(routes).searchParams.get('group_id')).toBe('1')
  expect(routes.logRequests.length).toBeGreaterThan(before)

  // Detail drawer: maintenance link for a live group, provider link opens a
  // new tab, deleted-attempt group renders the "Deleted · #id" text only.
  await openLogs(page, `?selected_request_id=${requestIDs.mapped}`)
  const dialog = page.getByRole('dialog', { name: 'Request log details' })
  await expect(dialog).toBeVisible()
  const upstream = dialog
    .locator('[data-testid="log-detail__section"]')
    .filter({ hasText: 'Upstream execution' })

  const groupLink = upstream.locator('[data-testid="log-route-identity__group-link"]')
  await expect(groupLink).toHaveAttribute('href', '/groups/1')
  await expect(groupLink).toHaveAttribute('aria-label', 'View group alpha maintenance page')

  const providerLink = upstream.locator(
    `[data-testid="log-route-identity__provider"][href="${PROVIDER_URL}"]`,
  )
  await expect(providerLink).toHaveAttribute('target', '_blank')
  await expect(providerLink).toHaveAttribute('rel', /noopener/u)
  await expect(providerLink).toHaveAttribute(
    'aria-label',
    `Open provider website ${PROVIDER_URL} in a new tab`,
  )

  const deletedAttempt = page.locator('[data-testid="log-attempt"]').first()
  await expect(deletedAttempt.locator('[data-testid="log-route-identity__group"]')).toHaveText(
    'Deleted · #99',
  )
  await expect(
    deletedAttempt.locator('[data-testid="log-route-identity__group-link"]'),
  ).toHaveCount(0)
})

test('request timing tones by provider feedback status, not raw threshold', async ({ page }) => {
  await installRequestLogDisplayRoutes(page, (items) =>
    items.map((item, index) => (index === 0 ? { ...item, feedback_status: 'slow' } : item)),
  )
  await openLogs(page)

  const slow = page.locator('[data-testid="logs-list__timing"][data-tone="slow"]')
  await expect(slow).toHaveCount(1)
  await expect(slow).toHaveText('16.0s / 24.0s')
  const timingCell = records(page).first().getByRole('cell').nth(-2)
  await expect(timingCell).toContainText('16.0s / 24.0s')
  await expect(records(page).nth(1).locator('[data-tone="slow"]')).toHaveCount(0)

  const mapping = page.getByTestId('logs-list__model-mapping')
  await expect(mapping).toHaveCount(1)
  await expect(mapping).toHaveText('gpt-5.6-luna')
  await expect(page.getByRole('button', { name: 'View model mapping' })).toHaveCount(0)
})

test('group selector search narrows options and immediately commits group_id', async ({ page }) => {
  const routes = await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  // hasSearch selectors expose a button trigger; the popup's search input
  // owns the combobox role.
  await page.getByRole('button', { name: 'Any-attempt Group' }).click()
  const listbox = page.getByRole('listbox')
  // "Any attempt" entry plus the two fixture groups.
  await expect(listbox.getByRole('option')).toHaveCount(3)

  const search = page.getByRole('combobox', { name: 'Search options' })
  await expect(search).toBeFocused()
  await search.fill('bet')
  const narrowed = listbox.getByRole('option')
  await expect(narrowed).toHaveCount(1)
  await expect(narrowed.first()).toHaveText('beta')
  await narrowed.first().click()

  await expect(page).toHaveURL(/group_id=2/u)
  expect(latestLogRequest(routes).searchParams.get('group_id')).toBe('2')
})

test('client model selector searches historical models', async ({ page }) => {
  const routes = await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  await page.getByRole('button', { name: 'Client model' }).click()
  const listbox = page.getByRole('listbox')
  await expect(listbox.getByRole('option')).toHaveCount(4)

  const search = page.getByRole('combobox', { name: 'Search options' })
  await search.fill('zzz')
  await expect(listbox.getByRole('option')).toHaveCount(0)
  await expect(page.getByText('No matches').last()).toBeVisible()

  await search.fill('work')
  const narrowed = listbox.getByRole('option')
  await expect(narrowed).toHaveCount(1)
  await narrowed.first().click()

  await expect(page).toHaveURL(/client_model=worker/u)
  expect(latestLogRequest(routes).searchParams.get('client_model')).toBe('worker')
})

test('inline model and affinity shortcuts apply canonical filters', async ({ page }) => {
  const routes = await installRequestLogDisplayRoutes(page, (items) =>
    items.map((item) => ({
      ...item,
      affinity_key: 'abcdef0123456789****0123456789fedcba',
    })),
  )
  await openLogs(page)

  const modelShortcut = records(page).first().getByTestId('logs-list__model')
  await expect(modelShortcut).toHaveClass(/astryx-button/u)
  await expect(modelShortcut).toHaveAttribute('data-variant', 'ghost')
  await expect(modelShortcut).toHaveAccessibleName('Show only logs for model worker')
  await modelShortcut.click()
  await expect(page).toHaveURL(/client_model=worker/u)
  await expect.poll(() => routes.logRequests.length).toBe(2)
  expect(latestLogRequest(routes).searchParams.get('client_model')).toBe('worker')

  const affinityShortcut = page.getByTestId('logs-affinity-key-filter').first()
  await expect(affinityShortcut).toHaveClass(/astryx-button/u)
  await expect(affinityShortcut).toHaveAttribute('data-variant', 'ghost')
  await expect(affinityShortcut).toHaveAccessibleName(
    'Show only logs for affinity scope key abcdef0123456789****0123456789fedcba',
  )
  await affinityShortcut.click()
  await expect(page).toHaveURL(/affinity_key=abcdef0123456789/u)
  await expect.poll(() => routes.logRequests.length).toBe(3)
  expect(latestLogRequest(routes).searchParams.get('affinity_key')).toBe(
    'abcdef0123456789****0123456789fedcba',
  )
})

test('applied chips mirror advanced filters and removal issues a fresh query', async ({ page }) => {
  const routes = await installRequestLogDisplayRoutes(page)
  await openLogs(page, '?upstream_model=gpt-5.6-luna')

  const chip = page.getByRole('button', {
    name: 'Remove filter Attempt upstream model gpt-5.6-luna',
  })
  await expect(chip).toBeVisible()
  // The More-filters badge counts advanced dimensions only.
  await expect(page.getByRole('button', { name: 'More filters' })).toContainText('1')

  const before = routes.logRequests.length
  await chip.click()
  await expect(page).not.toHaveURL(/upstream_model=/u)
  await expect.poll(() => routes.logRequests.length).toBe(before + 1)
  expect(latestLogRequest(routes).searchParams.has('upstream_model')).toBe(false)
})

test('advanced drawer opens via panel=filters and validates like classic', async ({ page }) => {
  const routes = await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  await page.getByRole('button', { name: 'More filters' }).click()
  await expect(page).toHaveURL(/panel=filters/u)
  const drawer = page.getByRole('dialog', { name: 'More filters' })
  await expect(drawer).toBeVisible()
  await expect(drawer.getByText('Retry attempts', { exact: true })).toBeVisible()
  await drawer.getByText('Retry attempts', { exact: true }).click()
  await expect(drawer.getByRole('combobox', { name: 'Channel' })).toBeVisible()
  await expect(drawer.getByRole('combobox', { name: 'Access key' })).toBeVisible()

  // Invalid affinity input blocks the apply path — no request leaves.
  const before = routes.logRequests.length
  await drawer.getByRole('textbox', { name: 'Affinity scope key' }).fill('not-a-canonical-key')
  await drawer.getByRole('button', { name: 'Apply', exact: true }).click()
  await expect(page.locator('#logs-filter-error')).toContainText('canonical 16')
  await page.waitForTimeout(300)
  expect(routes.logRequests).toHaveLength(before)
})

test('cursor pagination: next pushes log_cursors, previous pops, page size commits limit', async ({
  page,
}) => {
  const routes = await installRequestLogTableRoutes(page)
  await openLogs(page, '?limit=20')

  await expect(records(page)).toHaveCount(4)
  const next = page.getByRole('button', { name: 'Next' })
  await expect(next).toBeEnabled()

  await next.click()
  await expect(page).toHaveURL(/log_cursors=/u)
  await expect.poll(() => latestLogRequest(routes).searchParams.get('cursor')).toBe('p2')
  await expect
    .poll(() => new URL(page.url()).searchParams.getAll('log_cursors'))
    .toEqual(['["p2"]'])
  await expect(page.getByText('page-two-0').first()).toBeVisible()
  // The page indicator advances past page 1.
  await expect(page.getByRole('navigation', { name: 'Pagination' })).toContainText('2')

  await page.getByRole('button', { name: 'Previous' }).click()
  await expect(page).not.toHaveURL(/log_cursors=/u)
  await expect.poll(() => latestLogRequest(routes).searchParams.get('cursor')).toBeNull()

  const requestCount = routes.logRequests.length
  await page.getByRole('combobox', { name: 'Items per page' }).click()
  await page.getByRole('option', { name: '50 / page' }).click()
  await expect(page).toHaveURL(/limit=50/u)
  await expect.poll(() => routes.logRequests.length).toBe(requestCount + 1)
  expect(new URL(page.url()).searchParams.has('log_cursors')).toBe(false)
  expect(latestLogRequest(routes).searchParams.get('limit')).toBe('50')
  expect(latestLogRequest(routes).searchParams.get('cursor')).toBeNull()
})

test('pagination exposes Astryx component contracts without inventing page totals', async ({
  page,
}) => {
  await installRequestLogTableRoutes(page)
  await openLogs(page, '?limit=20')
  await expect(records(page)).toHaveCount(4)

  const pagination = page.getByRole('navigation', { name: 'Pagination' })
  await expect(pagination).not.toHaveText(/\bof\s+\d+\b/u)
  await expect(pagination.getByRole('button', { name: 'Next' })).toBeEnabled()
  await expect(pagination.getByRole('button', { name: 'Previous' })).toHaveAttribute(
    'aria-disabled',
    'true',
  )
})

test('a failed page transition restores the previous URL and preserves stale rows', async ({
  page,
}) => {
  const routes = await installRequestLogTableRoutes(page)
  await openLogs(page)
  await expect(records(page)).toHaveCount(4)

  routes.failNextList()
  await page.getByRole('button', { name: 'Next' }).click()

  // Classic semantics: the failed transition rolls the URL back to its origin
  // while the previous page's rows stay on screen. The stale banner is
  // transient — the restored query returns to its cached success state, so
  // the durable assertions are the restored URL and preserved rows.
  await expect(page).not.toHaveURL(/log_cursors=/u)
  await expect(records(page)).toHaveCount(4)

  // Retrying the transition is clicking Next again.
  await page.getByRole('button', { name: 'Next' }).click()
  await expect(page).toHaveURL(/log_cursors=/u)
  await expect(page.getByText('page-two-0').first()).toBeVisible()
})

test('initial load failure renders the error state and retry recovers', async ({ page }) => {
  const routes = await installRequestLogTableRoutes(page)
  routes.failNextList()
  await page.goto('/logs', { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({ timeout: 60_000 })

  await expect(page.getByText('Unable to load request logs.')).toBeVisible()
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(records(page)).toHaveCount(4)
})

test('reapplying unchanged filters refetches instead of navigating', async ({ page }) => {
  const routes = await installRequestLogTableRoutes(page)
  await openLogs(page, '?from_ms=1700000000000&to_ms=1700003600000&status=success&limit=50')
  const initial = routes.logRequests.length

  await applyButton(page).click()
  await expect.poll(() => routes.logRequests.length).toBe(initial + 1)
  // Same signature → refresh path: URL must stay identical (still carries the
  // original params, nothing extra serialized).
  expect(latestLogRequest(routes).searchParams.get('status')).toBe('success')
})

test('invalid affinity key in the URL blocks the list and every apply path', async ({ page }) => {
  const routes = await installRequestLogTableRoutes(page)
  await page.goto('/logs?affinity_key=not-a-canonical-key', { waitUntil: 'commit' })
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({ timeout: 60_000 })

  await expect(page.locator('#logs-filter-error')).toContainText('canonical 16')
  expect(routes.logRequests).toHaveLength(0)

  await applyButton(page).click()
  await page.waitForTimeout(300)
  expect(routes.logRequests).toHaveLength(0)

  await page.getByRole('button', { name: 'More filters' }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Apply', exact: true }).click()
  await page.waitForTimeout(300)
  expect(routes.logRequests).toHaveLength(0)
})

test('access-key principal: scoped filters, seven tracks, no admin-only affordances', async ({
  page,
}) => {
  const routes = await installRequestLogTableRoutes(page, 'access_key')
  await openLogs(
    page,
    `?affinity_key=${encodeURIComponent('0123456789abcdef****fedcba9876543210')}`,
  )

  await expect(records(page)).toHaveCount(4)
  await expect(page.getByTestId('logs-list').getByRole('columnheader')).toHaveCount(7)
  await expect(page.getByTestId('logs-affinity-key-filter')).toHaveCount(0)
  // The URL's affinity param is stripped from the outgoing request entirely.
  expect(latestLogRequest(routes).searchParams.has('affinity_key')).toBe(false)

  // No group selector; client model degrades to free text.
  await expect(page.getByRole('button', { name: 'Any-attempt Group' })).toHaveCount(0)
  await expect(page.getByRole('textbox', { name: 'Client model' })).toBeVisible()

  await page.getByRole('button', { name: 'More filters' }).click()
  const drawer = page.getByRole('dialog', { name: 'More filters' })
  await expect(drawer).toBeVisible()
  await expect(drawer.getByRole('combobox', { name: 'Access key' })).toHaveCount(0)
  await expect(drawer.getByRole('textbox', { name: 'Affinity scope key' })).toHaveCount(0)
  await expect(drawer.getByText('Retry attempts', { exact: true })).toHaveCount(0)
})

test('filter transitions swap rows for the skeleton instead of stale data', async ({ page }) => {
  const routes = await installRequestLogTableRoutes(page)
  await openLogs(page)
  await expect(records(page)).toHaveCount(4)

  routes.delayNextList(800)
  await page.getByRole('button', { name: 'Next' }).click()

  await expect(page.getByRole('status', { name: 'Loading request logs…' })).toBeVisible()
  await expect(records(page)).toHaveCount(0)
  await expect(page.getByText('page-two-0').first()).toBeVisible({ timeout: 10_000 })
})

test('legacy /monitor?tab=logs query normalizes to the usage surface', async ({ page }) => {
  const routes = await installRequestLogTableRoutes(page)
  await page.goto(
    '/monitor?tab=logs&from_ms=1700000000000&selected_request_id=11111111-1111-4111-8111-111111111111&status=success',
    { waitUntil: 'commit' },
  )
  await expect(page.locator('[data-testid="astryx-shell"]')).toBeVisible({ timeout: 60_000 })

  const url = new URL(page.url())
  expect(url.searchParams.get('tab')).toBe(null)
  expect(url.searchParams.get('range')).toBe('24h')
  for (const key of ['from_ms', 'selected_request_id', 'status']) {
    expect(url.searchParams.has(key)).toBe(false)
  }
  await expect(page.getByTestId('logs-tab')).toHaveCount(0)
  expect(routes.logRequests).toHaveLength(0)
})

test('narrow viewports keep results usable in the card layout', async ({ page }) => {
  await page.setViewportSize({ width: 480, height: 800 })
  await installRequestLogDisplayRoutes(page)
  await openLogs(page)

  await expect(records(page)).toHaveCount(4)
  // Card mode exposes per-cell labels that desktop columns hide.
  await expect(
    records(page).first().getByText('Provider first / duration', { exact: true }),
  ).toBeVisible()
  await expect(records(page).first().getByText('Model / protocol', { exact: true })).toBeVisible()
})
