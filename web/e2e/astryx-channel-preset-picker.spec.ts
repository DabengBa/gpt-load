import { expect, test } from '@playwright/test'

test('channel options stay out of the Tab sequence while arrow keys and Enter work', async ({
  page,
}) => {
  await page.goto('/e2e/fixtures/channel-preset-picker.html')
  await page.getByRole('button', { name: 'Other channels' }).click()
  const search = page.getByRole('combobox')
  await expect(search).toBeFocused()
  const options = page.getByRole('listbox').getByRole('option')
  await expect(options.nth(1)).toBeVisible()
  expect(
    await options.evaluateAll((rows) => rows.map((row) => (row as HTMLElement).tabIndex)),
  ).toEqual(Array(await options.count()).fill(-1))
  await search.press('ArrowDown')
  await expect(search).toHaveAttribute(
    'aria-activedescendant',
    (await options.nth(1).getAttribute('id'))!,
  )
  await search.press('ArrowUp')
  const first = options.first()
  await expect(search).toHaveAttribute('aria-activedescendant', (await first.getAttribute('id'))!)
  await expect(search).toBeFocused()
  const selected = page.getByRole('button', { name: 'Channel 3', exact: true })
  await search.press('Enter')
  await expect(options).toHaveCount(0)
  await expect(selected).toBeFocused()
  await selected.press('Enter')
  await expect(search).toBeFocused()
  await search.press('Escape')
  await expect(selected).toBeFocused()
})

test('search ranks name matches above aliases and highlights the query', async ({ page }) => {
  await page.goto('/e2e/fixtures/channel-preset-picker.html')
  await page.getByRole('button', { name: 'Other channels' }).click()
  const search = page.getByRole('combobox')
  await search.fill('sky')
  const options = page.getByRole('listbox').getByRole('option')
  await expect(options).toHaveCount(5)
  await expect(options.nth(0)).toContainText('Sky First')
  await expect(options.nth(1)).toContainText('Sky Included')
  await expect(options.nth(2)).toContainText('Identifier Alias')
  await expect(options.nth(3)).toContainText('Term Alias')
  await expect(options.nth(4)).toContainText('Description Alias')
  await expect(options.nth(0).locator('mark')).toHaveText('Sky')
  await expect(options.nth(2).locator('mark')).toHaveText('sky')
  await expect(options.nth(4).locator('mark')).toHaveText('sky')
})

test('unmatched search offers the compatible fallback and selects it with Enter', async ({
  page,
}) => {
  await page.goto('/e2e/fixtures/channel-preset-picker.html')
  await page.getByRole('button', { name: 'Other channels' }).click()
  const search = page.getByRole('combobox')
  await search.fill('zzzznonexistent')
  await expect(page.getByText('No channels match', { exact: true })).toBeVisible()
  await expect(
    page.getByText('Use this option only if the provider supports the OpenAI API.', {
      exact: true,
    }),
  ).toBeVisible()
  const alternative = page.getByRole('option', {
    name: 'Use OpenAI-compatible channel',
    exact: true,
  })
  await expect(alternative).toBeVisible()
  await expect(search).toHaveAttribute(
    'aria-activedescendant',
    (await alternative.getAttribute('id'))!,
  )
  await search.press('Enter')
  await expect(
    page.getByRole('button', { name: 'OpenAI Compatible', exact: true }),
  ).toHaveAttribute('aria-pressed', 'true')
})

test('arrow navigation clamps at both ends and Enter selects the highlighted row', async ({
  page,
}) => {
  await page.goto('/e2e/fixtures/channel-preset-picker.html')
  await page.getByRole('button', { name: 'Other channels' }).click()
  const search = page.getByRole('combobox')
  await search.fill('sky')
  const options = page.getByRole('listbox').getByRole('option')
  await expect(options).toHaveCount(5)
  const first = options.first()
  const last = options.last()
  for (let index = 0; index < 8; index += 1) await search.press('ArrowDown')
  await expect(search).toHaveAttribute('aria-activedescendant', (await last.getAttribute('id'))!)
  for (let index = 0; index < 8; index += 1) await search.press('ArrowUp')
  await expect(search).toHaveAttribute('aria-activedescendant', (await first.getAttribute('id'))!)
  for (let index = 0; index < 4; index += 1) await search.press('ArrowDown')
  await expect(search).toHaveAttribute('aria-activedescendant', (await last.getAttribute('id'))!)
  await search.press('Enter')
  await expect(options).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Description Alias', exact: true })).toBeFocused()
})

test('Enter during IME composition does not commit a search selection', async ({ page }) => {
  await page.goto('/e2e/fixtures/channel-preset-picker.html')
  await page.getByRole('button', { name: 'Other channels' }).click()
  const search = page.getByRole('combobox')
  await search.fill('sky')
  const options = page.getByRole('listbox').getByRole('option')
  await expect(options).toHaveCount(5)

  // CJK IME confirms a candidate with Enter; nativeEvent.isComposing is true
  // for that keystroke, so the picker must keep the popover open and not
  // commit the half-composed query as a selection.
  await search.evaluate((input) => {
    input.dispatchEvent(
      new KeyboardEvent('keydown', {
        key: 'Enter',
        bubbles: true,
        cancelable: true,
        isComposing: true,
      }),
    )
  })
  await expect(options).toHaveCount(5)
  await expect(search).toBeFocused()

  // A subsequent non-composing Enter still selects normally.
  await search.press('Enter')
  await expect(options).toHaveCount(0)
})
