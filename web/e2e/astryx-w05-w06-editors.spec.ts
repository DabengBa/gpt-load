import { expect, test, type Locator, type Page } from '@playwright/test'

const FIXTURE = '/e2e/fixtures/w05-w06-editors.html'

async function describedText(input: Locator): Promise<string> {
  const ids = await input.evaluate((element) =>
    (element.getAttribute('aria-describedby') ?? '').split(/\s+/u).filter(Boolean),
  )
  const texts = await Promise.all(
    ids.map((id) =>
      input
        .page()
        .locator(`[id="${id}"]`)
        .first()
        .textContent()
        .catch(() => ''),
    ),
  )
  return texts.join(' ')
}

async function openFixture(page: Page) {
  await page.goto(FIXTURE)
  await page.evaluate(() => localStorage.setItem('gpt-load.locale', 'en-US'))
  await page.reload()
  await expect(page.locator('#w06-single')).toBeVisible()
  await expect(page.locator('#w05')).toBeVisible()
}

test('W06 credential field uses Astryx TextArea with accessible error linkage', async ({
  page,
}) => {
  await openFixture(page)
  const host = page.locator('#w06-single')
  const input = host.locator('#channel-credentials')

  await expect(input).toHaveAccessibleName(/Key content/)
  await expect(input).toHaveAttribute('aria-required', 'true')
  await expect(input).toHaveAttribute('autocomplete', 'off')
  await expect(input).toHaveAttribute('autocapitalize', 'none')
  await expect(input).toHaveAttribute('spellcheck', 'false')
  expect(await describedText(input)).toContain('Paste one API key on a single line.')

  await input.fill('{"api_key":')
  await expect(input).toHaveAttribute('aria-invalid', 'true')
  expect(await describedText(input)).toContain('Enter one valid JSON object, not an array.')

  await input.fill('sk-fixture')
  await expect(input).not.toHaveAttribute('aria-invalid', 'true')
  expect(await describedText(input)).not.toContain('Enter one valid JSON object')

  await page.goto(`${FIXTURE}?structured`)
  await expect(page.locator('#w06-structured .astryx-text-area').first()).toBeVisible()
  const structured = page.locator('#w06-structured').getByRole('textbox', {
    name: 'Credential content',
  })
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'])
  const paste = async (value: string) => {
    await page.evaluate((text) => navigator.clipboard.writeText(text), value)
    await structured.focus()
    await structured.press('ControlOrMeta+a')
    await structured.press('ControlOrMeta+v')
    await expect(structured).toHaveValue(value)
  }
  await paste('{"client_id":')
  await expect(structured).toHaveAttribute('aria-invalid', 'true')
  await expect(structured).toHaveAccessibleDescription(/Enter one valid JSON object/)
  await paste('{"client_id":"fixture","client_secret":"test-only"}')
  await expect(structured).not.toHaveAttribute('aria-invalid', 'true')
})

test('W05 header rules use Astryx TextInput with hidden error linkage', async ({ page }) => {
  await openFixture(page)
  const editor = page.getByRole('region', { name: 'Header rules' })
  await editor.getByRole('button', { name: 'Add rule' }).click()

  await expect(editor.locator('.astryx-text-input')).toHaveCount(2)
  const name = editor.getByLabel('Header name').first()
  const value = editor.getByLabel('Header value').first()
  await name.fill('X-Trace-Id')
  await value.fill('abc-123')
  await expect(page.locator('#w05-value')).toHaveText(
    '{"set":{"X-Trace-Id":"abc-123"},"default":{},"remove":[]}',
  )

  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').nth(1).fill('x-trace-id')
  await expect(editor.getByLabel('Header name').nth(1)).toHaveAccessibleDescription(
    'Duplicate header names are not allowed (case-insensitive).',
  )
  await expect(name).toHaveAttribute('aria-invalid', 'true')
  expect(await describedText(name)).toContain('Duplicate header names')
  await expect(page.locator('#w05-valid')).toHaveText('false')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('true')

  await editor.getByRole('button', { name: 'Delete rule' }).nth(1).click()
  await expect(page.locator('#w05-valid')).toHaveText('true')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('false')
  await expect(page.locator('#w05-value')).toHaveText(
    '{"set":{"X-Trace-Id":"abc-123"},"default":{},"remove":[]}',
  )
})

test('W06 single credential is compact and fixed while structured remains resizable', async ({
  page,
}) => {
  await openFixture(page)
  const single = page.locator('#w06-single textarea')
  await expect(single).toHaveCSS('resize', 'none')
  expect((await single.boundingBox())?.height).toBe(44)
  await page.goto(`${FIXTURE}?structured`)
  const structured = page.locator('#w06-structured textarea')
  await expect(structured).toHaveCSS('resize', 'vertical')
  expect((await structured.boundingBox())!.height).toBeGreaterThan(44)
})

test('W05 errors have one accessible description and inputs retain mono mobile typography', async ({
  page,
}) => {
  await page.setViewportSize({ width: 500, height: 800 })
  await openFixture(page)
  const editor = page.getByRole('region', { name: 'Header rules' })
  await editor.getByRole('button', { name: 'Add rule' }).click()
  const name = editor.getByLabel('Header name').first()
  await name.fill('X-Trace-Id')
  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').nth(1).fill('x-trace-id')
  await expect(name).toHaveAccessibleDescription(
    'Duplicate header names are not allowed (case-insensitive).',
  )
  await expect(name).toHaveCSS('font-size', '16px')
  expect(await name.evaluate((el) => getComputedStyle(el).fontFamily)).toMatch(/mono/i)
})

test('W05 reports edits from user actions and survives external reset in StrictMode', async ({
  page,
}) => {
  await openFixture(page)
  await page.goto(`${FIXTURE}?strict`)
  await expect(page.locator('#w05')).toBeVisible()
  await expect(page.locator('#w05-valid')).toHaveText('true')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('false')

  const editor = page.getByRole('region', { name: 'Header rules' })
  await editor.getByRole('button', { name: 'Add rule' }).click()
  await expect(page.locator('#w05-valid')).toHaveText('false')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('true')
  await expect(page.locator('#w05-value')).toHaveText('{"set":{},"default":{},"remove":[]}')
  await editor.getByLabel('Header name').first().fill('X-Trace-Id')
  await editor.getByLabel('Header value').first().fill('abc-123')
  await expect(page.locator('#w05-valid')).toHaveText('true')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('false')
  await expect(page.locator('#w05-value')).toHaveText(
    '{"set":{"X-Trace-Id":"abc-123"},"default":{},"remove":[]}',
  )

  await editor.getByRole('button', { name: 'Add rule' }).click()
  await editor.getByLabel('Header name').nth(1).fill('x-trace-id')
  await expect(page.locator('#w05-valid')).toHaveText('false')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('true')
  await page.locator('#w05-reset').click()
  await expect(editor.locator('.astryx-text-input')).toHaveCount(0)
  await expect(page.locator('#w05-valid')).toHaveText('true')
  await expect(page.locator('#w05-invalid-edits')).toHaveText('false')
  await expect(page.locator('#w05-value')).toHaveText('{"set":{},"default":{},"remove":[]}')
})
