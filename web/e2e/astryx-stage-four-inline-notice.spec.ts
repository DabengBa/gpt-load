import { expect, test } from '@playwright/test'

test('default notices use Banner roles and retain glyph and action slots', async ({ page }) => {
  await page.goto('/e2e/fixtures/stage-four-notice.html')
  const status = page.locator('#status .astryx-banner-frame')
  await expect(status).toHaveAttribute('role', 'status')
  await expect(status).toContainText('Saved')
  await expect(status).toContainText('★')
  await expect(status.getByRole('button', { name: 'Retry' })).toBeVisible()
  const alert = page.locator('#alert .astryx-banner-frame')
  await expect(alert).not.toHaveAttribute('role', 'alert')
  await expect(alert.locator('.astryx-banner-message')).toHaveAttribute('role', 'alert')
  await expect(alert.getByRole('alert')).toContainText('Failed')
  await expect(alert.getByRole('button', { name: 'Fix' })).toBeVisible()
})

test('compact, ledger and auth appearances remain custom notices', async ({ page }) => {
  await page.goto('/e2e/fixtures/stage-four-notice.html')
  for (const id of ['hint', 'ledger', 'ledger-hint', 'auth']) {
    const host = page.locator(`#${id}`)
    await expect(host.locator('.astryx-banner-frame')).toHaveCount(0)
    await expect(
      host.getByRole(id === 'ledger' || id === 'auth' ? 'alert' : 'status'),
    ).toBeVisible()
  }
  await expect(page.locator('#auth [aria-hidden=true]')).toBeHidden()
})
