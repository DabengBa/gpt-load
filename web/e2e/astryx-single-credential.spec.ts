import { expect, test } from '@playwright/test'

test.setTimeout(90000)

for (const { width, status } of [
  { width: 1280, status: 'blacklisted' },
  { width: 390, status: 'cooldown' },
  { width: 320, status: 'blacklisted' },
  { width: 390, status: 'disabled' },
  { width: 1280, status: 'available' },
]) {
  test(`single credential ${status} at ${width}px`, async ({ page }) => {
    page.on('pageerror', (error) => console.error(error.message))
    await page.setViewportSize({ width, height: 900 })
    await page.addInitScript(() => localStorage.setItem('gpt-load.auth-key', 'fixture-auth'))
    let credential: Record<string, unknown> | null = {
      credential_id: 11,
      secret_version: 1,
      mask: 'fixture-mask',

      effective_status: status,
      recent_success_count: 0,
      recent_failure_count: 1,
      consecutive_failure_count: 1,
      last_failure_category: 'invalid_key',
      last_failure_summary:
        width === 1280
          ? 'Invalid channel credential'
          : width === 320
            ? 'Upstream returned HTTP 401: credential-rejected-with-a-very-long-unbroken-diagnostic-token'
            : 'Upstream returned HTTP 401',
      last_status_code: 401,
      cooldown_until_ms: status === 'cooldown' ? 2000000000000 : null,
      recovery:
        status === 'cooldown'
          ? { mode: 'cooldown', automatic: true, at_ms: 2000000000000 }
          : status === 'blacklisted'
            ? { mode: 'scheduled_release', automatic: true, at_ms: null }
            : { mode: status === 'disabled' ? 'manual' : 'none', automatic: false, at_ms: null },
    }
    const requests: string[] = []
    let restoreAttempts = 0
    await page.route('**/api/**', async (route) => {
      const path = new URL(route.request().url()).pathname
      if (path.includes('/credential') && route.request().method() !== 'GET')
        expect(route.request().headers()['x-credential-id']).toBe('11')
      requests.push(`${route.request().method()} ${path}`)
      let data: unknown = null
      if (path === '/api/auth/session') data = { authenticated: true, principal_type: 'admin' }
      else if (path === '/api/groups/7')
        data = {
          id: 7,
          name: 'Fixture group',
          channel_id: 'openai',
          params: {},
          provider_url: null,

          service_status: 'unavailable',
          service_status_reason: 'no_models',
          credential_configured: credential !== null,
          credential_status: credential?.effective_status ?? null,
          model_count: 0,
        }
      else if (path === '/api/groups/7/settings') {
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
        data = {
          name: 'Fixture group',
          channel_id: 'openai',
          params: {},
          provider_url: null,
          enabled: true,
          site_access: { user_id: '', token_configured: false, site_root_url: '', snapshot: null },
          overrides: { ...runtime, parameter_overrides: [] },
          effective: runtime,
          proxy: {
            configured_mode: 'inherit',
            effective_mode: 'direct',
            effective_source: 'default',
            has_auth: false,
          },
        }
      } else if (path === '/api/groups/7/credential/test')
        data = {
          outcome: 'passed',
          model: 'fixture-model',
          protocol: 'openai-completions',
          latency_ms: 1,
          reason: null,
          recovered: true,
          log_id: null,
          tested_at_ms: 1700000000000,
        }
      else if (path === '/api/groups/7/credential/restore') {
        restoreAttempts++
        if (width === 1280 && status === 'blacklisted' && restoreAttempts === 1) {
          await route.fulfill({ status: 500, json: { code: 'ERROR', message: 'failed' } })
          return
        }
        credential = {
          ...credential,
          effective_status: 'available',
          cooldown_until_ms: null,
          recovery: { mode: 'none', automatic: false, at_ms: null },
        }
        data = credential
      } else if (path === '/api/groups/7/credential') {
        if (route.request().method() === 'DELETE') credential = null
        if (route.request().method() === 'PUT') {
          expect(route.request().postDataJSON()).toEqual({ credential: 'fixture-new-value' })
          credential = {
            ...credential,
            secret_version: 2,
            mask: 'updated-mask',
            recent_success_count: 42,
            recent_failure_count: 0,
            consecutive_failure_count: 0,
            last_failure_category: 'ok',
            last_failure_summary: undefined,
            last_status_code: null,
          }
          data = credential
        } else data = { credential }
      } else if (path === '/api/channels')
        data = {
          items: [
            {
              channel_id: 'openai',
              name: 'OpenAI',
              mark: 'OA',
              icon: 'openai',
              search_terms: [],
              description: '',
              default_base_url: 'https://api.openai.com',
              param_fields: [],
              credential_fields: [],
              connection: { credential_input: 'batch_text' },
              capabilities: { model_discovery: true, outbound_proxy: false },
              routes: [],
              client_protocols: [],
            },
          ],
          total: 1,
        }
      else {
        await route.fulfill({
          status: 404,
          json: { code: 'NOT_FOUND', message: 'fixture unavailable' },
        })
        return
      }
      await route.fulfill({ json: { code: 0, message: 'ok', data } })
    })
    await page.goto('/groups/7?tab=credentials', { waitUntil: 'commit' })
    const apiKeys = page.getByRole('region', { name: 'API keys', exact: true })
    await expect(apiKeys).toBeVisible({ timeout: 30_000 })
    await expect(apiKeys.getByText('fixture-mask', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Connection settings' }).click()
    const connection = page.getByRole('dialog', { name: 'Connection settings' })
    await expect(connection.getByRole('button', { name: 'Update key', exact: true })).toHaveCount(0)
    await expect(apiKeys.getByRole('button', { name: 'Update key', exact: true })).toHaveAttribute(
      'data-variant',
      'secondary',
    )
    await connection.getByRole('button', { name: 'Close' }).click()

    const detailsToggle = apiKeys.getByRole('button', { name: 'Details', exact: true })
    const collapseToggle = apiKeys.getByRole('button', { name: 'Collapse', exact: true })
    const diagnostics = apiKeys.locator('dl')
    await expect(detailsToggle).toBeVisible()
    await expect(collapseToggle).toHaveCount(0)
    await expect(diagnostics).toBeHidden()
    await expect(apiKeys.getByText('Success', { exact: true })).toBeVisible()
    await expect(apiKeys.getByText('0', { exact: true }).first()).toBeVisible()
    await detailsToggle.click()
    await expect(diagnostics).toBeVisible()
    await expect(collapseToggle).toBeVisible()
    await expect(detailsToggle).toHaveCount(0)
    await expect(diagnostics.getByText('Consecutive failures', { exact: true })).toBeVisible()
    if (status === 'blacklisted')
      await expect(diagnostics.getByText('Returns after the local blacklist delay')).toBeVisible()
    if (status === 'disabled')
      await expect(
        diagnostics.getByText('Enable the group to check credential status'),
      ).toBeVisible()
    await expect(diagnostics).toHaveCSS('font-variant-numeric', 'tabular-nums')
    // Each diagnostic column stacks its label above its value.
    const pairs = diagnostics.locator(':scope > div')
    await expect(pairs).toHaveCount(3)
    for (const pair of await pairs.all()) {
      const term = await pair.locator('dt').boundingBox()
      const value = await pair.locator('dd').boundingBox()
      expect(term && value).toBeTruthy()
      if (!term || !value) continue
      expect(term.y + term.height).toBeLessThanOrEqual(value.y + 2)
      expect(Math.abs(term.x - value.x)).toBeLessThanOrEqual(4)
    }
    if (width === 1280) {
      const first = await pairs.first().boundingBox()
      const last = await pairs.last().boundingBox()
      expect(first && last && Math.abs(first.y - last.y)).toBeLessThanOrEqual(3)
    }

    expect(await apiKeys.evaluate((node) => node.scrollWidth <= node.clientWidth)).toBe(true)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await expect(
      apiKeys.getByRole('button', { name: /credential details|More actions/i }),
    ).toHaveCount(0)
    await expect(apiKeys.getByRole('button', { name: 'Test connection' })).toHaveCount(0)
    await expect(apiKeys.getByRole('button', { name: 'Delete', exact: true })).toHaveCount(0)
    if (width === 1280) {
      await expect(apiKeys.getByText('Invalid channel credential', { exact: true })).toHaveCount(1)
      await expect(
        apiKeys.getByText('Invalid channel credential · Invalid channel credential'),
      ).toHaveCount(0)
    } else {
      await expect(apiKeys.getByText('Upstream returned HTTP 401')).toBeVisible()
      await expect(diagnostics.getByRole('button', { name: 'Copy', exact: true })).toBeVisible()
      if (width === 320) {
        await expect(diagnostics.getByText(/very-long-unbroken-diagnostic-token/)).toBeVisible()
        expect(await diagnostics.evaluate((node) => node.scrollWidth <= node.clientWidth)).toBe(
          true,
        )
      }
    }
    await apiKeys.screenshot({ path: test.info().outputPath(`details-${width}.png`) })
    await collapseToggle.click()
    await expect(diagnostics).toBeHidden()
    await expect(detailsToggle).toBeVisible()
    await page.screenshot({ path: test.info().outputPath(`problem-${width}.png`), fullPage: true })
    await expect(page.locator('#settings-general input[type=checkbox]')).toHaveCount(0)
    const restore = apiKeys.getByRole('button', { name: 'Restore now', exact: true })
    if (status === 'blacklisted' || status === 'cooldown') {
      await expect(restore).toBeVisible()
      await restore.focus()
      await page.keyboard.press('Enter')
      await expect.poll(() => requests).toContain('POST /api/groups/7/credential/restore')
      if (width === 1280 && status === 'blacklisted') {
        await expect(page.getByText('Unable to restore the channel credential now')).toBeVisible()
        await expect(restore).toBeEnabled()
        await restore.click()
      }
    }
    await expect(restore).toHaveCount(0)
    await expect(apiKeys.getByText('Success', { exact: true })).toBeVisible()
    await expect(apiKeys.getByText('0', { exact: true }).first()).toBeVisible()
    await apiKeys.getByRole('button', { name: 'Update key', exact: true }).click()
    const credentialInput = apiKeys.getByLabel('New API key')
    await expect(credentialInput).toBeVisible()
    await expect(credentialInput).toHaveAttribute('type', 'password')
    await expect(credentialInput).toHaveAttribute('autocomplete', 'new-password')
    await expect(credentialInput).toHaveAttribute('spellcheck', 'false')
    await expect(apiKeys.getByRole('button', { name: 'Save key', exact: true })).toBeVisible()
    await expect(apiKeys.getByRole('button', { name: 'Cancel', exact: true })).toBeVisible()
    await expect(page.locator('.astryx-text-input input[type=password]')).toBeVisible()
    await credentialInput.fill('fixture-new-value')
    if (status === 'available') {
      // TextInput must keep the native form Enter submission path.
      await credentialInput.press('Enter')
    } else {
      await apiKeys.getByRole('button', { name: 'Save key', exact: true }).click()
    }
    await expect(apiKeys.getByText('42', { exact: true }).first()).toBeVisible()
    await expect(detailsToggle).toHaveCount(0)
    await page.screenshot({
      path: test.info().outputPath(`credential-${width}.png`),
      fullPage: true,
    })
    expect(requests).not.toContain('DELETE /api/groups/7/credential')
    expect(requests).not.toContain('POST /api/groups/7/credential/test')
  })
}
