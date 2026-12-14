import { expect, test, type Page } from '@playwright/test'

const site = {
  status: 'ok',
  site_root_url: 'https://site.example',
  site_name: 'Example Site',
  remaining_amount: 123.45,
  currency_symbol: '$',
  effective_group: 'long-group-name-without-spaces-abcdefghijklmnopqrstuvwxyz-0123456789',
  group_ratio: 1.25,
  fetched_at_ms: 1_700_000_000_000,
  last_error: '',
}
const base = {
  name: 'Visual acceptance group',
  channel_id: 'openai',
  params: {},
  provider_url: 'https://site.example',
}
const snapshot = { ...site, announcement_count: 3 }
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
}
const channel = {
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

async function badgeStyle(page: Page, text: string) {
  const label = page.getByText(text, { exact: true })
  await expect(label).toHaveCount(1)
  return await label.evaluate((element) => {
    const root = element.closest('[class*="astryx-badge"]') ?? element.parentElement!
    const style = getComputedStyle(root)
    return {
      backgroundColor: style.backgroundColor,
      color: style.color,
      hasDot: root.querySelector('span[aria-hidden="true"], svg') !== null,
    }
  })
}

async function mock(
  page: Page,
  locale = 'en-US',
  longNames = false,
  providerUrl = base.provider_url,
  tokenConfigured = true,
) {
  await page.addInitScript((locale) => {
    localStorage.setItem('gpt-load.auth-key', 'visual-test')
    localStorage.setItem('gpt-load.locale', locale)
  }, locale)
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    let data: unknown = {}
    if (path === '/api/auth/session') data = { authenticated: true, principal_type: 'admin' }
    if (path === '/api/channels') data = { items: [channel], total: 1 }
    if (path === '/api/groups/options') data = []
    if (path === '/api/groups')
      data = {
        observed_at_ms: 1_700_000_000_000,
        summary: { total: 2, available: 2, unavailable: 0, disabled: 0 },
        items: [
          {
            ...base,
            id: 1,
            name: longNames ? 'production-us-east-primary' : base.name,
            status: 'available',
            model_count: 1,
            client_model_count: 1,
            credential_configured: true,
            credential_status: 'available',
            site_info: site,
          },
          {
            ...base,
            id: 2,
            name: longNames ? 'production-us-east-backup' : 'Second group',
            status: 'available',
            model_count: 1,
            client_model_count: 1,
            credential_configured: true,
            credential_status: 'available',
            site_info: { ...site, remaining_amount: null, group_ratio: 2, status: 'error' },
          },
        ],
        pagination: { page: 1, page_size: 100, total_items: 2, total_pages: 1 },
      }
    if (path === '/api/groups/1')
      data = {
        ...base,
        id: 1,
        service_status: 'available',
        service_status_reason: null,
        credential_configured: true,
        credential_status: 'available',
        model_count: 1,
      }
    if (path === '/api/groups/1/settings')
      data = {
        ...base,
        provider_url: providerUrl,
        enabled: true,
        overrides: {},
        effective: runtime,
        proxy: {
          configured_mode: 'inherit',
          effective_mode: 'direct',
          effective_source: 'default',
          has_auth: false,
        },
        site_access: {
          user_id: 'operator-123',
          token_configured: tokenConfigured,
          site_root_url: providerUrl === base.provider_url ? site.site_root_url : providerUrl,
          snapshot: tokenConfigured ? snapshot : null,
        },
      }
    if (path === '/api/groups/1/models') data = { items: [], total: 0, pending: 0 }
    if (path === '/api/groups/1/credential') data = { credential: null }
    await route.fulfill({ json: { code: 0, message: 'ok', data } })
  })
}

async function noPageOverflow(page: Page) {
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    ),
  ).toBeLessThanOrEqual(1)
}

test('provider website validation is recoverable in creation and settings', async ({ page }) => {
  await mock(page)
  for (const path of ['/import?mode=new', '/groups/1']) {
    await page.goto(path)
    const field = page.getByRole('textbox', { name: /Provider website/ })
    if (path.startsWith('/import'))
      await page.getByRole('textbox', { name: /Credential content/ }).fill('test-key')
    const button = page.getByRole('button', {
      name: path.startsWith('/import') ? 'Create Group' : 'Save settings',
    })
    const message = page.locator('.astryx-field-status').filter({
      hasText:
        'Enter a valid HTTP or HTTPS provider website URL without credentials or a fragment.',
    })
    for (const invalid of [
      'https://site.example/#pricing',
      'https://user:pass@site.example',
      'ftp://site.example',
      'https://site.example/%zz',
    ]) {
      await field.fill(invalid)
      await expect(message).toBeVisible()
      await expect(button).toBeDisabled()
      await expect(field).toHaveValue(invalid)
      await expect(page.getByText(/^Site root\s+https:\/\/site\.example$/)).toHaveCount(0)
    }
    if (path.startsWith('/import')) {
      for (const invalid of ['https://site.example:65536', 'https://site.example:99999']) {
        await field.fill(invalid)
        await expect(message).toBeVisible()
        await expect(button).toBeDisabled()
        await expect(field).toHaveValue(invalid)
        await expect(page.getByText(/^Site root\s+https:\/\/site\.example(?!:)/)).toHaveCount(0)
      }
    }
    await field.fill('https://site.example/pricing?plan=pro')
    await expect(message).toHaveCount(0)
    await expect(button).toBeEnabled()
    await expect(page.getByText(/^Site root\s+https:\/\/site\.example$/)).toHaveCount(1)
  }
})

test('legacy provider port stays readable and does not block unrelated settings edits', async ({
  page,
}) => {
  await mock(page, 'en-US', false, 'https://site.example:99999')
  await page.goto('/groups/1')
  const field = page.getByRole('textbox', { name: /Provider website/ })
  await expect(field).toHaveValue('https://site.example:99999')
  await page.getByRole('textbox', { name: 'Name', exact: true }).fill('Updated group')
  const save = page.getByRole('button', { name: 'Save settings' })
  await expect(save).toBeEnabled()
  await field.fill('https://site.example:65536')
  await expect(save).toBeDisabled()
  await expect(field).toHaveAttribute('aria-invalid', 'true')
  await field.fill('https://site.example:99999')
  await expect(save).toBeEnabled()
})

for (const configured of [false, true]) {
  test(`legacy provider port blocks ${configured ? 'replacing' : 'adding'} a site token`, async ({
    page,
  }) => {
    await mock(page, 'en-US', false, 'https://site.example:99999', configured)
    await page.goto('/groups/1')
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const connection = page.getByRole('dialog', { name: 'Connection settings' })
    const token = connection.getByLabel('Access token')
    const save = page.getByRole('button', { name: 'Save settings' })
    const error = page
      .locator('.astryx-field-status')
      .filter({ hasText: 'Enter a valid HTTP or HTTPS provider website URL' })
    await token.fill('new-secret')
    await expect(error).toBeVisible()
    await expect(page.getByRole('textbox', { name: /Provider website/ })).toHaveAttribute(
      'aria-invalid',
      'true',
    )
    await expect(save).toBeDisabled()
    await token.fill('')
    await expect(error).toHaveCount(0)
    if (configured) {
      await connection.getByRole('button', { name: 'Clear token' }).click()
      await expect(error).toHaveCount(0)
      await connection.getByRole('button', { name: /Undo/ }).click()
    }
    await token.fill('new-secret')
    await page.getByRole('textbox', { name: /Provider website/ }).fill('https://site.example:8443')
    await expect(page.getByRole('textbox', { name: /Provider website/ })).toHaveAttribute(
      'aria-invalid',
      'true',
    )
  })
}

test('legacy provider port validates changed site user ID only while a token remains configured', async ({
  page,
}) => {
  await mock(page, 'en-US', false, 'https://site.example:99999')
  await page.goto('/groups/1')
  await page.getByRole('button', { name: 'Connection settings' }).click()
  const connection = page.getByRole('dialog', { name: 'Connection settings' })
  const userId = connection.getByRole('textbox', { name: 'User ID' })
  const save = page.getByRole('button', { name: 'Save settings' })
  const error = page
    .locator('.astryx-field-status')
    .filter({ hasText: 'Enter a valid HTTP or HTTPS provider website URL' })
  await userId.fill('  operator-123  ')
  await expect(error).toHaveCount(0)
  await userId.fill('new-user')
  await expect(error).toBeVisible()
  await expect(page.getByRole('textbox', { name: /Provider website/ })).toHaveAttribute(
    'aria-invalid',
    'true',
  )
  await expect(save).toBeDisabled()
  await userId.fill('operator-123')
  await expect(error).toHaveCount(0)
  await userId.fill('new-user')
  await connection.getByRole('button', { name: 'Clear token' }).click()
  await connection.getByRole('button', { name: /Undo/ }).click()
  await expect(error).toBeVisible()
  await expect(page.getByRole('textbox', { name: /Provider website/ })).toHaveAttribute(
    'aria-invalid',
    'true',
  )
})

test('missing provider website is named inside the connection dialog while other fields stay editable', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await mock(page, 'en-US')
  await page.goto('/groups/1')
  const provider = page
    .locator('#settings-general')
    .getByRole('textbox', { name: /Provider website/ })
  const name = page.getByRole('textbox', { name: 'Name', exact: true })
  const save = page.getByRole('button', { name: 'Save settings' })

  await provider.fill('')
  await expect(provider).toHaveValue('')
  await page.getByRole('button', { name: 'Connection settings' }).click()
  const connection = page.getByRole('dialog', { name: 'Connection settings' })
  const dialogValidation = connection
    .getByRole('alert')
    .filter({ hasText: 'Set a provider website' })

  await expect(provider).toHaveValue('')
  await expect(connection.getByRole('textbox', { name: 'User ID' })).toHaveValue('operator-123')
  await expect(dialogValidation).toHaveCount(1)
  await expect(name).toHaveValue('Visual acceptance group')
  await expect(connection).toBeVisible()
  await expect(dialogValidation).toContainText('Set a provider website')
  await expect(dialogValidation).not.toContainText('User ID')
  await expect(save).toBeDisabled()
  const dialogBox = (await connection.boundingBox())!
  const noticeBox = (await dialogValidation.boundingBox())!
  expect(noticeBox.x).toBeGreaterThanOrEqual(dialogBox.x)
  expect(noticeBox.y).toBeGreaterThanOrEqual(dialogBox.y)
  expect(noticeBox.x + noticeBox.width).toBeLessThanOrEqual(dialogBox.x + dialogBox.width)
  expect(noticeBox.y + noticeBox.height).toBeLessThanOrEqual(dialogBox.y + dialogBox.height)

  await expect(provider).toBeEmpty()
  await page.getByRole('button', { name: 'Close' }).click()
  await expect(dialogValidation).toHaveCount(0)
  await expect(page.getByRole('alert').filter({ hasText: 'Set a provider website' })).toHaveCount(1)
  await expect(save).toBeDisabled()

  await provider.fill('https://site.example')
  await expect(provider).toHaveValue('https://site.example')
  await expect(page.getByRole('alert').filter({ hasText: 'Set a provider website' })).toHaveCount(0)

  await name.fill('Recovered group')
  await expect(name).toHaveValue('Recovered group')
  await provider.fill('')
  await expect(
    page
      .getByRole('alert')
      .filter({ hasText: 'User ID and a valid provider website are required' }),
  ).toHaveCount(0)
  await expect(page.getByRole('alert').filter({ hasText: 'Set a provider website' })).toHaveCount(1)
  await expect(save).toBeDisabled()
  await provider.fill('https://site.example')
  await expect(save).toBeEnabled()
})

test('legacy provider port allows changing site user ID without a configured token', async ({
  page,
}) => {
  await mock(page, 'en-US', false, 'https://site.example:99999', false)
  await page.goto('/groups/1')
  await page.getByRole('button', { name: 'Connection settings' }).click()
  const connection = page.getByRole('dialog', { name: 'Connection settings' })
  await connection.getByRole('textbox', { name: 'User ID' }).fill('new-user')
  await expect(page.getByRole('button', { name: 'Save settings' })).toBeEnabled()
  await expect(page.getByRole('textbox', { name: /Provider website/ })).not.toHaveAttribute(
    'aria-invalid',
    'true',
  )
})

test('long common-prefix group names remain fully readable beside mobile metrics', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 900 })
  await mock(page, 'en-US', true)
  await page.goto('/groups')
  for (const name of ['production-us-east-primary', 'production-us-east-backup']) {
    const row = page.getByRole('row').filter({ hasText: name })
    const link = row.getByRole('link', { name: `View details for ${name}` }).first()
    for (const index of [3, 4]) {
      await row.getByRole('cell').nth(index).scrollIntoViewIfNeeded()
      const geometry = await link.evaluate((element) => {
        const range = document.createRange()
        range.selectNodeContents(element)
        const textRects = [...range.getClientRects()].map(({ left, right, top, bottom }) => ({
          left,
          right,
          top,
          bottom,
        }))
        const cell = element.closest('td')!.getBoundingClientRect()
        return {
          textRects,
          cell: { left: cell.left, right: cell.right, top: cell.top, bottom: cell.bottom },
          scrollWidth: element.scrollWidth,
          clientWidth: element.clientWidth,
        }
      })
      expect(geometry.scrollWidth).toBeLessThanOrEqual(geometry.clientWidth)
      expect(geometry.textRects.length).toBeGreaterThan(1)
      for (const rect of geometry.textRects) {
        expect(rect.left).toBeGreaterThanOrEqual(geometry.cell.left)
        expect(rect.right).toBeLessThanOrEqual(geometry.cell.right)
        expect(rect.top).toBeGreaterThanOrEqual(geometry.cell.top)
        expect(rect.bottom).toBeLessThanOrEqual(geometry.cell.bottom)
      }
    }
  }
  await page.screenshot({ path: '../.tmp/site-info/long-names-390.png', fullPage: true })
  await page.getByText('$123.45').evaluate((metric) => {
    const cell = metric.closest('td')!
    let scroller = cell.parentElement
    while (
      scroller &&
      (!['auto', 'scroll'].includes(getComputedStyle(scroller).overflowX) ||
        scroller.scrollWidth <= scroller.clientWidth)
    )
      scroller = scroller.parentElement
    if (!scroller) throw new Error('Table scroller not found')
    scroller.scrollLeft +=
      cell.getBoundingClientRect().left - scroller.getBoundingClientRect().left - 120
  })
  const balanceBox = await page.getByText('$123.45').boundingBox()
  const nameBox = await page
    .getByRole('link', { name: 'View details for production-us-east-primary' })
    .first()
    .boundingBox()
  expect(balanceBox!.x).toBeGreaterThan(nameBox!.x + nameBox!.width)
  await page.screenshot({ path: '../.tmp/site-info/long-names-balance-390.png', fullPage: true })
  const link = page
    .getByRole('link', { name: 'View details for production-us-east-primary' })
    .first()
  await link.focus()
  await expect(link).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/\/groups\/1/)
  await page.goto('/groups')
  const manage = page.getByRole('button', {
    name: 'Manage credential for production-us-east-backup',
  })
  await manage.scrollIntoViewIfNeeded()
  await manage.click()
  await expect(page).toHaveURL(/\/groups\/2\?tab=credentials/)
})

test('mobile metrics retain group identity and expose ratio sync failure', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 })
  await mock(page)
  await page.goto('/groups')
  const row = page.getByRole('row').filter({ hasText: 'Second group' })
  await row.getByText('2.0x', { exact: true }).scrollIntoViewIfNeeded()
  await expect(
    row.getByRole('link', { name: 'View details for Second group' }).first(),
  ).toBeInViewport()
  await expect(row.getByText('Sync failed').last()).toBeInViewport()
  for (const name of ['Visual acceptance group', 'Second group']) {
    const groupRow = page.getByRole('row').filter({ hasText: name })
    const groupLink = groupRow.getByRole('link', { name: `View details for ${name}` }).first()
    for (const column of ['Account balance', 'API Key group ratio']) {
      const cell = groupRow.getByRole('cell').nth(column === 'Account balance' ? 3 : 4)
      await cell.scrollIntoViewIfNeeded()
      const boxes = await Promise.all([groupLink.boundingBox(), cell.boundingBox()])
      expect(boxes[0]).not.toBeNull()
      expect(boxes[1]).not.toBeNull()
      expect(boxes[0]!.x).toBeGreaterThanOrEqual(0)
      expect(boxes[0]!.x + boxes[0]!.width).toBeLessThanOrEqual(390)
      expect(boxes[1]!.x).toBeLessThan(390)
    }
  }
})

for (const [locale, status] of [
  ['en-US', 'Synced'],
  ['zh-CN', '已同步'],
]) {
  test(`site status and date use ${locale}; modified links keep browser behavior`, async ({
    page,
  }) => {
    await mock(page, locale)
    await page.goto('/groups/1')
    await expect(
      page.getByRole('heading', {
        name: locale === 'zh-CN' ? '站点访问详情' : 'Site access details',
      }),
    ).toHaveCount(0)
    await expect(page.getByLabel(locale === 'zh-CN' ? '访问令牌' : 'Access token')).toHaveCount(0)
    await page
      .getByRole('button', { name: locale === 'zh-CN' ? '连接设置' : 'Connection settings' })
      .click()
    await expect(
      page
        .getByRole('dialog', { name: locale === 'zh-CN' ? '连接设置' : 'Connection settings' })
        .getByLabel(locale === 'zh-CN' ? '访问令牌' : 'Access token'),
    ).toBeVisible()
    await page
      .getByRole('dialog')
      .getByRole('button', { name: locale === 'zh-CN' ? '关闭' : 'Close' })
      .click()
    const section = page.locator('#settings-general section[aria-label]')
    const summary = page.locator('#settings-general [data-slot="site-access-summary"]')
    await expect(summary).toHaveCount(1)
    await expect(summary).toContainText(status)
    await expect(summary).toContainText(locale === 'zh-CN' ? '自动刷新：60m' : 'Auto-refresh: 60m')
    await expect(section).toBeHidden()
    await page
      .getByRole('button', {
        name: locale === 'zh-CN' ? '展开站点凭据' : 'Expand site credentials',
      })
      .click()
    await expect(section).toContainText(locale === 'zh-CN' ? '账户余额' : 'Balance')
    await expect(section).toContainText(locale === 'zh-CN' ? 'API Key 分组' : 'API Key group')

    // Browser context uses the host timezone; derive the expected date there as well.
    const browserDate = await page.evaluate(
      ({ locale, timestamp }) =>
        new Intl.DateTimeFormat(locale, { dateStyle: 'short', timeStyle: 'short' }).format(
          timestamp,
        ),
      { locale, timestamp: site.fetched_at_ms },
    )

    await expect(summary).toContainText(browserDate)
    let syncRequests = 0
    await page.route('**/api/groups/1/site-info/retry', (route) => {
      if (route.request().method() !== 'POST') return route.fallback()
      syncRequests += 1
      return route.fulfill({ json: { code: 0, message: 'ok', data: null } })
    })
    await page
      .locator('#settings-general header')
      .getByRole('button', { name: locale === 'zh-CN' ? '同步' : 'Sync', exact: true })
      .click()
    await expect.poll(() => syncRequests).toBe(1)
    for (const modifier of ['ctrlKey', 'metaKey', 'shiftKey', 'altKey']) {
      expect(
        await section.locator('a').evaluate((el, modifier) => {
          let intercepted = false
          const stopNavigation = (event: Event) => {
            intercepted = event.defaultPrevented
            event.preventDefault()
          }
          document.addEventListener('click', stopNavigation, { once: true })
          const event = new MouseEvent('click', {
            bubbles: true,
            cancelable: true,
            [modifier]: true,
          })
          el.dispatchEvent(event)
          return intercepted
        }, modifier),
      ).toBe(false)
    }
  })
}

for (const width of [390, 1440]) {
  test(`site info visual paths ${width}`, async ({ page }) => {
    test.setTimeout(90_000)
    await page.setViewportSize({ width, height: 900 })
    await mock(page)
    await page.goto('/groups')
    await expect(
      page.getByRole('link', { name: 'View details for Visual acceptance group' }).first(),
    ).toBeVisible()
    await expect(page.getByText('$123.45')).toBeVisible()
    await expect(page.getByText('Groups are temporarily unavailable')).toHaveCount(0)
    await noPageOverflow(page)
    await page.screenshot({ path: `../.tmp/site-info/list-${width}.png`, fullPage: true })
    if (width === 390) {
      await page.getByText('$123.45').scrollIntoViewIfNeeded()
      await expect(page.getByText('$123.45')).toBeInViewport()
      await page.screenshot({ path: '../.tmp/site-info/list-390-scrolled.png', fullPage: true })
    }
    await page.goto('/groups/1')
    await expect(page.getByRole('heading', { name: 'Site access', exact: true })).toHaveCount(0)
    await page.getByRole('button', { name: 'Expand site credentials' }).click()
    await expect(page.getByRole('region', { name: 'Site access' })).toBeVisible()
    await expect(page.getByText(/123\.45/)).toBeVisible()
    await expect(page.getByText(/long-group-name-without-spaces/).first()).toBeVisible()
    await expect(page.getByRole('link', { name: /Announcements: 3|公告: 3/ })).toBeVisible()
    const siteForm = page.locator('#settings-general')
    const provider = siteForm.getByRole('textbox', { name: /Provider website/ })
    const channel = siteForm.getByRole('combobox', { name: 'Channel', exact: true })
    const providerLink = siteForm.getByRole('link', { name: /Open provider website/ })
    const rootHint = siteForm.getByText(/^Site root\s+https:\/\/site\.example/)
    if (width === 1440) await expect(rootHint).toHaveCount(0)
    const [providerBox, channelBox, linkBox] = await Promise.all([
      provider.boundingBox(),
      channel.boundingBox(),
      providerLink.boundingBox(),
    ])
    const nameBox = await page.getByRole('textbox', { name: 'Name', exact: true }).boundingBox()
    expect(nameBox).not.toBeNull()
    const upstreamCount = await siteForm.getByRole('textbox', { name: /Upstream URL/ }).count()
    expect(upstreamCount).toBe(0)
    expect(linkBox!.y + linkBox!.height).toBeLessThanOrEqual(providerBox!.y + providerBox!.height)
    await expect(providerLink).toHaveText('')

    const status = page.getByRole('region', { name: 'Site access' })
    const [statusBox, sectionBox] = await Promise.all([
      status.boundingBox(),
      siteForm.boundingBox(),
    ])
    const fieldsBottom = Math.max(
      providerBox!.y + providerBox!.height,
      channelBox!.y + channelBox!.height,
    )
    expect(statusBox!.y).toBeGreaterThanOrEqual(fieldsBottom)
    expect(statusBox!.width).toBeLessThanOrEqual(sectionBox!.width)
    expect(statusBox!.x).toBeGreaterThanOrEqual(sectionBox!.x)
    await expect(providerLink).toBeVisible()
    await expect(siteForm.getByText('https://provider.example', { exact: true })).toHaveCount(0)
    await noPageOverflow(page)
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const connection = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(connection.getByRole('textbox', { name: 'User ID' })).toBeVisible()
    await expect(connection.getByLabel('Access token')).toBeVisible()
    await connection.getByRole('button', { name: 'Clear token' }).focus()
    await expect(connection.getByRole('button', { name: 'Clear token' })).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(connection.getByRole('button', { name: 'Undo' })).toBeVisible()
    await page.keyboard.press('Enter')
    await expect(connection.getByRole('button', { name: 'Clear token' })).toBeVisible()
    await page.getByRole('button', { name: 'Close' }).click()
    await page.getByRole('region', { name: 'Site access' }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: `../.tmp/site-info/detail-${width}.png`, fullPage: true })
    await page.locator('#settings-general').screenshot({
      path: `../.tmp/site-info/site-access-${width}.png`,
    })
    await page.goto('/import?mode=new')
    await expect(page.getByText('Group name', { exact: false }).first()).toBeVisible()
    await page.getByRole('textbox', { name: /Provider website/ }).fill('https://site.example')
    await page.getByRole('textbox', { name: 'User ID' }).fill('operator-123')
    await page.getByLabel('Access token').fill('example-secret')
    await expect(page.getByLabel('Access token')).toHaveAttribute('type', 'password')
    await noPageOverflow(page)
    await page.screenshot({ path: `../.tmp/site-info/create-${width}.png`, fullPage: true })
  })
}

test('title availability badge is subtle, clear/undo controls stay grouped, and announcements use an internal arrow', async ({
  page,
}) => {
  test.setTimeout(90_000)
  await page.setViewportSize({ width: 1440, height: 900 })
  await mock(page)
  await page.goto('/groups/1')

  const available = await badgeStyle(page, 'Available')
  expect(available.hasDot).toBe(true)
  expect(available.backgroundColor).toBe('rgb(230, 243, 236)')
  expect(available.color).toBe('rgb(26, 107, 63)')

  await page.getByRole('button', { name: 'Connection settings' }).click()
  const connection = page.getByRole('dialog', { name: 'Connection settings' })
  const saved = connection.getByText('Saved', { exact: true })
  const clear = connection.getByRole('button', { name: 'Clear token' })
  const tokenRow = saved.locator('xpath=..')
  expect(await tokenRow.evaluate((row) => row.textContent ?? '')).not.toContain('·')
  const [savedBox, clearBox] = await Promise.all([saved.boundingBox(), clear.boundingBox()])
  expect(clearBox!.x).toBeGreaterThan(savedBox!.x)
  expect(
    Math.abs(savedBox!.y + savedBox!.height / 2 - (clearBox!.y + clearBox!.height / 2)),
  ).toBeLessThan(8)
  expect(await clear.evaluate((button) => button.getAttribute('data-variant'))).toBe('ghost')
  await clear.hover()
  await page.waitForTimeout(250)
  expect(await clear.evaluate((button) => getComputedStyle(button).color)).toBe('rgb(208, 59, 59)')

  await clear.click()
  await expect(connection.getByRole('button', { name: /Undo/ })).toBeVisible()
  await connection.getByRole('button', { name: /Undo/ }).click()
  await expect(clear).toBeVisible()

  await page.getByRole('button', { name: 'Close' }).click()
  const siteForm = page.locator('#settings-general')
  await siteForm.getByRole('button', { name: 'Expand site credentials' }).click()
  const announcements = siteForm.getByRole('link', { name: /Announcements: 3/ })
  const arrow = announcements.locator('svg path')
  expect(await arrow.getAttribute('d')).toBe('m9 18 6-6-6-6')

  const ledger = page
    .getByRole('region', { name: 'Site access' })
    .locator('[data-slot="site-access-ledger"]')
  const ledgerColumns = await ledger.evaluate(
    (element) => getComputedStyle(element).gridTemplateColumns,
  )
  const widths = ledgerColumns.split(/\s+/).map(parseFloat)
  expect(widths).toHaveLength(3)
  expect(widths[1]).toBeGreaterThan(widths[0] * 2)
  expect(Math.abs(widths[0] - widths[2])).toBeLessThan(8)

  await page.setViewportSize({ width: 390, height: 900 })
  await noPageOverflow(page)
})
