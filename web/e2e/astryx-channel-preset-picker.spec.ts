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
  const selected = page.getByRole('button', { name: 'Channel 4', exact: true })
  await search.press('Enter')
  await expect(options).toHaveCount(0)
  await expect(selected).toBeFocused()
  await selected.press('Enter')
  await expect(search).toBeFocused()
  await search.press('Escape')
  await expect(selected).toBeFocused()
})
