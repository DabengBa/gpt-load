import { expect, test } from '@playwright/test'

test('mobile keyboard selection collapses and retains useful focus', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/e2e/fixtures/section-navigation.html')
  const nav = page.getByRole('navigation', { name: 'Sections' })
  const trigger = nav.locator('button[aria-expanded]')
  await expect(trigger).toHaveAttribute('aria-expanded', 'false')
  await trigger.focus()
  await page.keyboard.press('Enter')
  await expect(trigger).toHaveAttribute('aria-expanded', 'true')
  await expect(nav.getByRole('button', { name: 'Disabled' })).toBeDisabled()
  const option = nav.getByRole('button', { name: 'Two', exact: true })
  await option.focus()
  await page.keyboard.press('Enter')
  const selected = nav.getByRole('button', { name: 'Two', exact: true })
  await expect(selected).toHaveAttribute('aria-expanded', 'false')
  await expect(option).toHaveCount(1) // only the renamed trigger remains
  await expect
    .poll(() =>
      page.evaluate(() => {
        const active = document.activeElement
        return active?.getAttribute('aria-expanded') === 'false' || active?.id === 'two'
      }),
    )
    .toBe(true)
})

test('mobile keyboard selection of the current section restores trigger focus', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/e2e/fixtures/section-navigation.html')
  const nav = page.getByRole('navigation', { name: 'Sections' })
  const trigger = nav.locator('button[aria-expanded]')
  await trigger.focus()
  await page.keyboard.press('Enter')
  const current = nav.locator('ul[id]').getByRole('button', { name: 'One', exact: true })
  await expect(current).toHaveAttribute('aria-current', 'page')
  await current.focus()
  await page.keyboard.press('Space')
  await expect(trigger).toHaveAttribute('aria-expanded', 'false')
  await expect(trigger).toBeFocused()
})

test('desktop selection remains a link and marks the selected location', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/e2e/fixtures/section-navigation.html')
  const nav = page.getByRole('navigation', { name: 'Sections' })
  const one = nav.getByRole('link', { name: 'One' })
  const two = nav.getByRole('link', { name: 'Two' })
  await expect(one).toHaveAttribute('aria-current', 'location')
  await expect(two).toHaveAttribute('href', '/?section=two')
  await two.click()
  await expect(two).toHaveAttribute('aria-current', 'location')
  await expect(two).toBeFocused()
  await expect(nav.getByRole('link', { name: 'Disabled' })).toHaveAttribute('aria-disabled', 'true')
})
