import { expect, test } from '@playwright/test'

const fixture = '/e2e/fixtures/stage-four-surfaces.html'

test('an unscoped Table keeps its Astryx painting', async ({ page }) => {
  await page.goto(fixture)
  const row = page.getByRole('row', { name: 'Row' })
  await expect(row).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await row.hover()
  await expect(row).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
})

for (const width of [390, 1280]) {
  test(`drawer aligns its slots and wraps keyboard focus at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 })
    await page.goto(fixture)
    const trigger = page.getByRole('button', { name: 'Open drawer' })
    await trigger.click()
    const drawer = page.getByRole('dialog')
    const close = drawer.getByRole('button', { name: 'Close' })
    const last = drawer.getByRole('button', { name: 'Last action' })
    await expect(close).toBeInViewport()
    await expect(drawer.getByText('Drawer subtitle')).toBeInViewport()
    expect(await drawer.evaluate((node) => Math.round(node.getBoundingClientRect().width))).toBe(
      width === 390 ? 390 : 640,
    )
    const gutter = await drawer
      .getByRole('button', { name: 'Body action' })
      .evaluate((node) =>
        Math.round(
          node.getBoundingClientRect().left - node.closest('dialog')!.getBoundingClientRect().left,
        ),
      )
    expect(gutter).toBe(width === 390 ? 19 : 25)
    const heading = drawer.getByRole('heading')
    expect(
      await heading.evaluate((node) =>
        Array.from([node, ...node.querySelectorAll('*')]).some(
          (part) =>
            getComputedStyle(part).textOverflow === 'ellipsis' &&
            part.scrollWidth > part.clientWidth,
        ),
      ),
    ).toBe(true)
    await last.focus()
    await page.keyboard.press('Tab')
    await expect(close).toBeFocused()
    await page.keyboard.press('Shift+Tab')
    await expect(last).toBeFocused()
    await page.keyboard.press('Tab')
    await expect(close).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(drawer).not.toBeVisible()
    await expect(trigger).toBeFocused()
  })
}
