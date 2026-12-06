import { expect, test } from '@playwright/test'

const fixturePath = '/e2e/fixtures/toast-viewport-bridge.html'

function liveRegion(page: import('@playwright/test').Page, politeness: 'polite' | 'assertive') {
  return page.locator(`[data-astryx-live-region="${politeness}"]`)
}

test('shared toast bus is bridged to persistent live regions with tone-specific announcements', async ({
  page,
}) => {
  await page.goto(fixturePath)
  await expect(page.getByRole('button', { name: 'Show info toast' })).toBeVisible()

  const polite = liveRegion(page, 'polite')
  const assertive = liveRegion(page, 'assertive')
  await page.getByRole('button', { name: 'Show info toast' }).click()
  await expect(polite).toContainText('Saved info toast')
  await expect(assertive).toHaveCount(1)
  await expect(assertive).toHaveText('')

  await page.getByRole('button', { name: 'Show error toast' }).click()
  await expect(assertive).toContainText('Failed error toast')
  await expect(polite).toHaveCount(1)

  const viewport = page.getByRole('region', { name: 'Notifications' })
  await expect(viewport).toHaveCount(1)
  await expect(viewport.getByText('Failed error toast')).toBeVisible()
  await expect(viewport.getByRole('button', { name: 'Dismiss notification' })).toHaveCount(1)
  await viewport.getByRole('button', { name: 'Dismiss notification' }).click()
  await expect(viewport).toHaveCount(0)
})

test('manual dismiss closes the viewport toast and restores focus', async ({ page }) => {
  await page.goto(fixturePath)
  const show = page.getByRole('button', { name: 'Show info toast' })
  await show.focus()
  await show.click()
  await expect(show).toBeFocused()

  const viewport = page.getByRole('region', { name: 'Notifications' })
  await expect(viewport).toBeVisible()
  await page.keyboard.press('F6')
  await expect
    .poll(() => viewport.evaluate((element) => element.contains(document.activeElement)))
    .toBe(true)

  await viewport.getByRole('button', { name: 'Dismiss notification' }).click()
  await expect(viewport).toHaveCount(0)
  await expect(show).toBeFocused()
  await expect(liveRegion(page, 'polite')).toHaveCount(1)
})

test('auto hide removes the toast while the live region stays mounted', async ({ page }) => {
  await page.goto(fixturePath)
  await page.getByRole('button', { name: 'Show auto toast' }).click()

  const viewport = page.getByRole('region', { name: 'Notifications' })
  await expect(viewport).toHaveCount(1)
  await expect(viewport.getByText('Auto hiding toast')).toBeVisible()
  await expect(viewport).toHaveCount(0, { timeout: 3_000 })
  await expect(liveRegion(page, 'polite')).toHaveCount(1)
})
