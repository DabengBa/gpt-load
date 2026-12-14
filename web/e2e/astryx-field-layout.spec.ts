import { expect, test, type Page, type Locator } from '@playwright/test'

import { installRequestLogTableRoutes } from './fixtures/request-log-display'

test.setTimeout(90_000)

const channel = {
  channel_id: 'openai',
  name: 'OpenAI',
  mark: 'OA',
  icon: 'openai',
  search_terms: ['openai'],
  description: '',
  default_base_url: 'https://api.openai.com',

  param_fields: [
    {
      key: 'base_url',
      label: 'Base URL',
      required: false,
      input_kind: 'url',
      sensitive: false,
      default_value: null,
    },
  ],
  credential_fields: [],
  connection: { credential_input: 'batch_text' },
  capabilities: {
    model_discovery: false,

    outbound_proxy: true,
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

const siteAccess = {
  user_id: '',
  token_configured: false,
  site_root_url: '',
  snapshot: null,
}

async function installFields(page: Page, theme: string, params: Record<string, string> = {}) {
  await page.addInitScript((theme) => {
    localStorage.setItem('gpt-load.auth-key', 'e2e-field-layout')
    localStorage.setItem('gpt-load.locale', 'zh-CN')
    localStorage.setItem('gpt-load.theme', theme)
  }, theme)
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    const base = {
      name: 'Geometry group',

      channel_id: 'openai',
      params,
      provider_url: null,
    }
    let data: unknown = {}
    if (path === '/api/auth/session') data = { authenticated: true, principal_type: 'admin' }
    if (path === '/api/channels') data = { items: [channel], total: 1 }
    if (path === '/api/groups/options') data = []
    if (path === '/api/groups/1')
      data = {
        ...base,
        id: 1,
        service_status: 'available',
        service_status_reason: null,
        credential_configured: false,
        credential_status: null,
        model_count: 0,
      }
    if (path === '/api/groups/1/settings')
      data = {
        ...base,
        enabled: true,
        site_access: siteAccess,
        overrides: { ...runtime, parameter_overrides: [] },
        effective: runtime,
        proxy: {
          configured_mode: 'inherit',
          effective_mode: 'direct',
          effective_source: 'default',
          has_auth: false,
        },
      }
    if (path === '/api/groups/1/models') data = { items: [], total: 0, pending: 0 }
    if (path === '/api/groups/1/credential') data = { credential: null }
    await route.fulfill({
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data }),
    })
  })
}

test('U004 group basic settings submit without multiplier', async ({ page }) => {
  await installFields(page, 'light')
  const puts: Record<string, unknown>[] = []
  page.on('request', (request) => {
    if (request.method() === 'PUT' && new URL(request.url()).pathname === '/api/groups/1/settings')
      puts.push(request.postDataJSON())
  })
  await page.goto('/groups/1', { waitUntil: 'commit' })
  await expect(page.getByRole('textbox', { name: '分组名称' })).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole('textbox', { name: '价格倍率' })).toHaveCount(0)
  await page.getByRole('textbox', { name: '分组名称' }).fill('Updated group')
  await page.getByRole('button', { name: '保存设置', exact: true }).click()
  await expect.poll(() => puts.length).toBe(1)
  expect(puts[0]).toMatchObject({ name: 'Updated group' })
  expect(puts[0]).not.toHaveProperty('price_multiplier')
})

async function expectUnclipped(locator: Locator) {
  const clipped = await locator.evaluate((root) =>
    Array.from(root.querySelectorAll('*')).some((el) => {
      const style = getComputedStyle(el)
      return style.textOverflow === 'ellipsis' && el.scrollWidth > el.clientWidth + 1
    }),
  )
  expect(clipped, 'visible control text must not be ellipsized').toBe(false)
}

test('optional upstream address is directly editable without a switch', async ({ page }) => {
  await installFields(page, 'light')
  await page.goto('/import', { waitUntil: 'commit' })
  const address = page.getByRole('textbox', { name: '上游基础地址', exact: true })
  await expect(address).toBeVisible({ timeout: 10_000 })
  await expect(address).not.toHaveAttribute('required', '')
  await expect(page.getByRole('switch', { name: '自定义上游地址' })).toHaveCount(0)
})

test('group settings exposes optional address without a switch', async ({ page }) => {
  await installFields(page, 'light')
  await page.goto('/groups/1', { waitUntil: 'commit' })
  await page.getByRole('button', { name: '连接设置', exact: true }).click()
  await expect(page.getByRole('textbox', { name: /上游地址/ })).toBeVisible({ timeout: 10_000 })
  await expect(page.getByRole('switch', { name: '自定义上游地址' })).toHaveCount(0)
})

test('parameter override preserves free model and value drafts until blur', async ({ page }) => {
  await installFields(page, 'light')
  const puts: Record<string, unknown>[] = []
  page.on('request', (request) => {
    if (request.method() === 'PUT' && new URL(request.url()).pathname === '/api/groups/1/settings')
      puts.push(request.postDataJSON())
  })
  await page.goto('/groups/1', { waitUntil: 'commit' })
  await page.getByText('高级配置', { exact: true }).click()
  const section = page.locator('#settings-parameters')
  await section.getByRole('button', { name: '添加规则', exact: true }).click()
  const model = section.getByRole('combobox', { name: '模型', exact: true })
  await expect(model).toHaveAttribute('list', /.+/)
  await model.fill('custom-model*')
  await model.blur()
  await expect(model).toHaveValue('custom-model*')
  await section.getByRole('textbox', { name: '参数路径', exact: true }).fill('temperature')
  const value = section.getByRole('textbox', { name: '值', exact: true })
  await value.fill('-')
  await expect(value).toHaveValue('-')
  await value.fill('0.7')
  await expect(section.getByRole('combobox', { name: '类型', exact: true })).toContainText('文本')
  await value.blur()
  await expect(section.getByRole('combobox', { name: '类型', exact: true })).toContainText('数字')
  await expect(value).toHaveValue('0.7')
  await page.getByRole('button', { name: '保存设置', exact: true }).click()
  await expect.poll(() => puts.length).toBe(1)
  expect(puts[0]).toMatchObject({
    overrides: {
      parameter_overrides: [{ match: { model: 'custom-model*' }, set: { temperature: 0.7 } }],
    },
  })
})

test('parameter override fields describe their own validation errors', async ({ page }) => {
  await installFields(page, 'light')
  await page.goto('/groups/1', { waitUntil: 'commit' })
  await page.getByText('高级配置', { exact: true }).click()
  const section = page.locator('#settings-parameters')
  await section.getByRole('button', { name: '添加规则', exact: true }).click()
  const model = section.getByRole('combobox', { name: '模型', exact: true })
  await model.fill('*invalid')
  await expect(model).toHaveAccessibleDescription('模型只支持精确值或末尾一个 * 的前缀匹配。')
  const modelErrorId = await model.getAttribute('aria-describedby')
  await model.fill('valid')
  await expect(model).not.toHaveAttribute('aria-describedby', /.+/)
  await model.fill('*invalid')
  await expect(model).toHaveAttribute('aria-describedby', modelErrorId!)
  await model.fill('valid')

  const path = section.getByRole('textbox', { name: '参数路径', exact: true })
  await path.fill('model')
  await expect(path).toHaveAccessibleDescription('不能设置或删除根字段 model、stream 或 store。')
  const pathErrorId = await path.getAttribute('aria-describedby')
  await path.blur()
  await expect(path).toHaveValue('model')
  await expect(path).toHaveAttribute('aria-describedby', pathErrorId!)
  await path.fill('temperature')
  await expect(path).not.toHaveAttribute('aria-describedby', /.+/)
  await path.fill('model')
  await expect(path).toHaveAttribute('aria-describedby', pathErrorId!)
  await path.fill('temperature')

  await section.getByRole('button', { name: '转 JSON', exact: true }).click()
  const json = section.getByRole('textbox', { name: '设置参数', exact: true })
  await json.fill('{')
  await expect(json).toHaveAccessibleDescription('JSON 格式不正确。')
  const jsonErrorId = await json.getAttribute('aria-describedby')
  await json.blur()
  await expect(json).toHaveValue('{')
  await expect(json).toHaveAttribute('aria-describedby', jsonErrorId!)
  await json.fill('{"temperature":0.7}')
  await expect(json).not.toHaveAttribute('aria-describedby', /.+/)
  await json.fill('{')
  await expect(json).toHaveAttribute('aria-describedby', jsonErrorId!)
  await json.fill('{"temperature":0.7}')
})

test('clearing an existing upstream sends the remaining params', async ({ page }) => {
  await installFields(page, 'light', { base_url: 'https://relay.example.test', region: 'west' })
  const puts: Record<string, unknown>[] = []
  page.on('request', (request) => {
    if (request.method() === 'PUT' && new URL(request.url()).pathname === '/api/groups/1/settings')
      puts.push(request.postDataJSON())
  })
  await page.goto('/groups/1', { waitUntil: 'commit' })
  const address = page.getByRole('textbox', { name: /上游地址/ })
  await expect(address).toHaveValue('https://relay.example.test')
  await address.fill('')
  await page.getByRole('button', { name: '保存设置', exact: true }).click()
  await expect.poll(() => puts.length).toBe(1)
  expect(puts[0]?.params).toEqual({ region: 'west' })
})
test('wide import keeps connection fields in a compact row', async ({ page }) => {
  await installFields(page, 'light')
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/import', { waitUntil: 'commit' })
  const name = page.getByRole('textbox', { name: /^分组名称/ })
  const url = page.getByRole('textbox', { name: /^上游基础地址/ })
  await expect(name).toBeVisible({ timeout: 10_000 })
  await expect(url).toBeVisible()
  const [nameBox, urlBox] = await Promise.all([name.boundingBox(), url.boundingBox()])
  expect(Math.abs(urlBox!.y - nameBox!.y)).toBeLessThan(30)
  expect(urlBox!.x).toBeGreaterThan(nameBox!.x + nameBox!.width)
})

test('empty credential state stays compact without hiding its action', async ({ page }) => {
  await installFields(page, 'light')
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/groups/1', { waitUntil: 'commit' })
  const empty = page.getByText('配置 API 密钥后即可启用当前分组路由请求。', { exact: true })
  const add = page.getByRole('button', { name: '配置密钥', exact: true })
  const models = page.getByText('模型与别名', { exact: true })
  await expect(empty).toBeVisible({ timeout: 10_000 })
  await expect(add).toBeVisible()
  await expect(models).toBeVisible()
  expect((await models.boundingBox())!.y - (await empty.boundingBox())!.y).toBeLessThan(110)
})

test('required channel address cannot be cleared in settings', async ({ page }) => {
  await installFields(page, 'light', { base_url: 'https://relay.example.test/v1' })
  await page.route('**/api/channels', (route) =>
    route.fulfill({
      json: {
        code: 0,
        message: 'ok',
        data: {
          items: [{ ...channel, param_fields: [{ ...channel.param_fields[0], required: true }] }],
          total: 1,
        },
      },
    }),
  )
  await page.goto('/groups/1', { waitUntil: 'commit' })
  const address = page.getByRole('textbox', { name: /上游地址/ })
  await expect(address).toHaveValue('https://relay.example.test/v1')
  await expect(address).toHaveAttribute('aria-required', 'true')
  await address.clear()
  await expect(page.getByRole('button', { name: '保存设置', exact: true })).toBeDisabled()
})

test('advanced settings follow the model section at desktop and mobile widths', async ({
  page,
}) => {
  await installFields(page, 'light')
  for (const width of [375, 1440]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/groups/1', { waitUntil: 'commit' })
    const models = page.getByText('模型与别名', { exact: true })
    const advanced = page
      .locator('#group-settings-advanced-target')
      .getByText('高级配置', { exact: true })
    await expect(models).toBeVisible({ timeout: 10000 })
    await expect(advanced).toBeVisible()
    expect(
      await models.evaluate(
        (el, other) =>
          Boolean(el.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING),
        await advanced.elementHandle(),
      ),
    ).toBe(true)
    const [modelBox, advancedBox] = await Promise.all([
      models.boundingBox(),
      advanced.boundingBox(),
    ])
    expect(advancedBox!.y).toBeGreaterThan(modelBox!.y)
  }
})

test('successful group delete navigates before stalled options refetch and survives reload', async ({
  page,
}) => {
  await installFields(page, 'light')
  let deleted = false
  // Keep options active: the detail page itself does not observe this query.
  await page.route('**/src/frontends/astryx/app/services.ts', async (route) => {
    const response = await route.fetch()
    const source = await response.text()
    expect(source).toContain('authRef.current = authSession;')
    const queryImport = source.match(/from\s+["']([^"']*tanstack_react-query[^"']*)["']/)
    expect(queryImport).not.toBeNull()
    await route.fulfill({
      response,
      body:
        `import { QueryObserver as DeleteTestObserver } from ${JSON.stringify(queryImport![1])};\n` +
        `import { groupOptionsQueryOptions as deleteTestOptions } from '/src/shared/control/resources/groups.ts';\n` +
        source.replace(
          'authRef.current = authSession;',
          'authRef.current = authSession; new DeleteTestObserver(queryClient, deleteTestOptions(apiClient)).subscribe(() => {});',
        ),
    })
  })
  let optionsBlocked = false
  await page.route('**/api/groups?*', async (route) => {
    await route.fulfill({
      contentType: 'application/json',
      body: JSON.stringify({
        code: 0,
        message: 'ok',
        data: {
          observed_at_ms: 1_700_000_000_000,
          summary: { total: 0, available: 0, unavailable: 0, disabled: 0 },
          items: [],
          pagination: { page: 1, page_size: 100, total_items: 0, total_pages: 0 },
        },
      }),
    })
  })
  const stalledOptions = Promise.withResolvers<void>()
  await page.route('**/api/groups/1', async (route) => {
    if (route.request().method() !== 'DELETE') return route.fallback()
    deleted = true
    await route.fulfill({
      contentType: 'application/json',
      body: JSON.stringify({ code: 0, message: 'ok', data: null }),
    })
  })
  await page.route('**/api/groups/options', async (route) => {
    if (!deleted || route.request().method() !== 'GET') return route.fallback()
    optionsBlocked = true
    await stalledOptions.promise
    await route.fallback()
  })
  try {
    await page.goto('/groups/1', { waitUntil: 'commit' })
    await page.getByText('高级配置', { exact: true }).click()
    await expect(page.getByRole('button', { name: '删除分组', exact: true })).toBeVisible({
      timeout: 60_000,
    })
    await page.getByRole('button', { name: '删除分组', exact: true }).click()
    const dialog = page.getByRole('dialog')
    await expect(dialog.getByRole('heading', { name: '删除分组“Geometry group”？' })).toBeVisible()
    const checkbox = dialog.getByRole('checkbox', { name: '我确认永久删除' })
    const confirm = dialog.getByRole('button', { name: '永久删除分组' })
    await expect(checkbox).not.toBeChecked()
    await expect(confirm).toBeDisabled()

    await checkbox.check()
    expect(deleted).toBe(false)
    await dialog.getByRole('button', { name: /删除/ }).click()
    await expect.poll(() => optionsBlocked).toBe(true)
    await expect(page).toHaveURL(/\/groups$/)
    stalledOptions.resolve()
    await page.reload()
    await expect(page).toHaveURL(/\/groups$/)
    await expect(page.locator('#groups-title')).toBeVisible()
    await expect(page.locator('#group-detail-title')).toHaveCount(0)
  } finally {
    stalledOptions.resolve()
  }
})

test('failed group delete keeps detail URL and confirmation dialog', async ({ page }) => {
  await installFields(page, 'light')
  await page.route('**/api/groups/1', async (route) => {
    if (route.request().method() !== 'DELETE') return route.fallback()
    await route.fulfill({
      status: 500,
      contentType: 'application/json',
      body: JSON.stringify({ code: 'INTERNAL_ERROR', message: 'delete failed', data: null }),
    })
  })
  await page.goto('/groups/1', { waitUntil: 'commit' })
  await page.getByText('高级配置', { exact: true }).click()
  await expect(page.getByRole('button', { name: '删除分组', exact: true })).toBeVisible({
    timeout: 60_000,
  })
  await page.getByRole('button', { name: '删除分组', exact: true }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByRole('checkbox', { name: '我确认永久删除' }).check()
  await dialog.getByRole('button', { name: /删除/ }).click()
  await expect(dialog.getByRole('alert')).toContainText('无法删除分组。')
  await expect(page).toHaveURL(/\/groups\/1$/)
  await expect(dialog.getByRole('checkbox', { name: '我确认永久删除' })).toBeChecked()
})

for (const width of [320, 768, 1440]) {
  for (const theme of ['light', 'dark']) {
    for (const path of ['/import', '/groups/1']) {
      test(`task surface ${path} ${width} ${theme}`, async ({ page }, testInfo) => {
        const errors: string[] = []
        page.on('pageerror', (error) => errors.push(error.message))
        await page.setViewportSize({ width, height: 900 })
        await installFields(page, theme)
        await page.goto(path, { waitUntil: 'load' })
        const title = page.locator(
          path === '/import' ? '#import-page-title' : '#group-detail-title',
        )
        await expect(title).toBeVisible({ timeout: 60_000 })
        const name = page.getByRole('textbox', { name: /^分组名称/ })
        await expect(name).toBeVisible()
        const titleSize = await title.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))
        expect(titleSize).toBeLessThanOrEqual(24)
        const box = await name.boundingBox()
        expect(box).not.toBeNull()
        expect(box!.x).toBeGreaterThanOrEqual(12)
        expect(box!.x + box!.width).toBeLessThanOrEqual(width - 12)
        // Task panels have an inset; retain a usable input width without
        // requiring it to extend through that inset.
        if (width === 320) expect(box!.width).toBeGreaterThanOrEqual(240)
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
          width,
        )
        await name.focus()
        await expect(name).toBeFocused()
        await page.screenshot({ path: testInfo.outputPath('task-surface.png'), fullPage: true })
        expect(errors).toEqual([])
      })
    }
  }
}

for (const width of [375, 1440]) {
  for (const theme of ['light', 'dark']) {
    test(`import field geometry ${width} ${theme}`, async ({ page }, testInfo) => {
      await page.setViewportSize({ width, height: 900 })
      await installFields(page, theme)
      await page.goto('/import', { waitUntil: 'commit' })
      await expect(page.getByRole('textbox', { name: '价格倍率', exact: true })).toHaveCount(0)
      await page.screenshot({ path: testInfo.outputPath('import.png'), fullPage: true })
      for (const name of ['上游基础地址', '供应商官网']) {
        const input = page.getByRole('textbox', { name: new RegExp(`^${name}`) })
        await expect(input).toBeVisible()
        const geometry = await input.evaluate((input) => {
          const wrapper = input.closest('.astryx-text-input') ?? input
          return {
            height: wrapper.getBoundingClientRect().height,
            border: getComputedStyle(wrapper).borderTopWidth,
          }
        })
        expect(geometry.height, name).toBeGreaterThanOrEqual(30)
        expect(parseFloat(geometry.border), name).toBeGreaterThan(0)
      }
    })
    test(`save bar geometry ${width} ${theme}`, async ({ page }, testInfo) => {
      await page.setViewportSize({ width, height: 900 })
      await installFields(page, theme)
      await page.goto('/groups/1', { waitUntil: 'commit' })
      const bar = page.locator('footer[data-status]')
      const groupName = page.locator('#settings-general').getByRole('textbox').first()
      await expect(groupName).toBeVisible()
      await expect(bar).toHaveCount(0)
      await groupName.fill('Edited group')
      await expect(bar).toBeVisible({ timeout: 60_000 })
      await page.screenshot({ path: testInfo.outputPath('group-sticky.png') })
      await testInfo.attach('save-bar-geometry', {
        body: JSON.stringify(await bar.boundingBox()),
        contentType: 'application/json',
      })
      if (width === 375) expect((await bar.boundingBox())?.height).toBeLessThanOrEqual(140)
      await expectUnclipped(bar)
      await page.getByText('高级配置', { exact: true }).click()
      await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
      const lastField = page.locator('main input:visible, main textarea:visible').last()
      const fieldBox = await lastField.boundingBox()
      const barBox = await bar.boundingBox()
      expect(fieldBox).not.toBeNull()
      expect(barBox).not.toBeNull()
      expect((fieldBox?.y ?? 0) + (fieldBox?.height ?? 0)).toBeLessThanOrEqual(barBox?.y ?? 0)
      await page.screenshot({ path: testInfo.outputPath('group-bottom.png') })
    })
    test(`log date and shortcut geometry ${width} ${theme}`, async ({ page }, testInfo) => {
      await page.setViewportSize({ width, height: 900 })
      await installRequestLogTableRoutes(page)
      await page.addInitScript((theme) => {
        localStorage.setItem('gpt-load.locale', 'zh-CN')
        localStorage.setItem('gpt-load.theme', theme)
      }, theme)
      await page.goto('/logs', { waitUntil: 'commit' })
      // Date editors and shortcuts share the existing compact filter surface.
      const filters = page.getByRole('form', { name: '请求日志筛选' })
      const shortcuts = filters.getByRole('group', { name: '快捷时间范围' })
      await expect(shortcuts).toBeVisible({ timeout: 60_000 })
      await expect(filters.getByRole('combobox', { name: '开始时间', exact: true })).toBeVisible()
      await expect(filters.getByRole('combobox', { name: '结束时间', exact: true })).toBeVisible()
      await page.screenshot({ path: testInfo.outputPath('logs.png'), fullPage: true })
      await expectUnclipped(shortcuts)
      expect(await shortcuts.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(
        1,
      )
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
      ).toBeLessThanOrEqual(1)
    })
  }
}
