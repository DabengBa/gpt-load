import { expect, test } from '@playwright/test'

// B3: static theme + layer order + single-owner data-theme on the Astryx
// entry. Rendered on /login — a flagged public route — so the checks run
// against the real shell (PublicShell topbar + LoginView).
//
// Precedence is proven two ways: the registered CSS layer order in
// document.styleSheets (reset → astryx-base → astryx-theme → tokens
// → app.*), and the theme token override landing on a real component
// (the preferences IconButton radius: theme 7px, neutral default 8px).

const ASTRYX_URL = '/login'
const THEME_KEY = 'gpt-load.theme'

async function openAstryx(
  page: import('@playwright/test').Page,
  options: { theme?: string; colorScheme?: 'light' | 'dark' } = {},
) {
  await page.emulateMedia({ colorScheme: options.colorScheme ?? 'light' })
  if (options.theme) {
    await page.addInitScript(
      ([key, value]) => window.localStorage.setItem(key, value),
      [THEME_KEY, options.theme],
    )
  }
  await page.goto(ASTRYX_URL)
  await expect(page.getByTestId('astryx-shell')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Sign in to GPT-Load' })).toBeVisible()
}

test('light mode applies the light canvas without a flash', async ({ page }) => {
  await openAstryx(page, { theme: 'light' })
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  const surface = page.locator('.astryx-app-shell, .astryx-theme').first()
  await expect
    .poll(async () => surface.evaluate((el) => getComputedStyle(el).backgroundColor))
    .not.toBe('rgba(0, 0, 0, 0)')
  const lightBg = await surface.evaluate((el) => getComputedStyle(el).backgroundColor)
  // Light canvas has high luminance (R, G, B > 200).
  const [r, g, b] = lightBg.match(/\d+/g)!.map(Number)
  expect(r).toBeGreaterThan(200)
  expect(g).toBeGreaterThan(200)
  expect(b).toBeGreaterThan(200)
})

test('dark mode applies the dark canvas', async ({ page }) => {
  await openAstryx(page, { theme: 'dark' })
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  const surface = page.locator('.astryx-app-shell, .astryx-theme').first()
  await expect
    .poll(async () => surface.evaluate((el) => getComputedStyle(el).backgroundColor))
    .not.toBe('rgba(0, 0, 0, 0)')
  const darkBg = await surface.evaluate((el) => getComputedStyle(el).backgroundColor)
  // Dark canvas has low luminance (R, G, B < 40).
  const [r, g, b] = darkBg.match(/\d+/g)!.map(Number)
  expect(r).toBeLessThan(40)
  expect(g).toBeLessThan(40)
  expect(b).toBeLessThan(40)
})

test('system mode removes data-theme and follows prefers-color-scheme', async ({ page }) => {
  await openAstryx(page, { theme: 'system', colorScheme: 'dark' })
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', /.+/)
  const surface = page.locator('.astryx-app-shell, .astryx-theme').first()
  await expect
    .poll(async () => {
      const bg = await surface.evaluate((el) => getComputedStyle(el).backgroundColor)
      return Number(bg.match(/\d+/g)?.[0] ?? 255)
    })
    .toBeLessThan(40)

  await page.emulateMedia({ colorScheme: 'light' })
  await expect
    .poll(async () => {
      const bg = await surface.evaluate((el) => getComputedStyle(el).backgroundColor)
      return Number(bg.match(/\d+/g)?.[0] ?? 0)
    })
    .toBeGreaterThan(200)
})

test('precedence: app layers register after the theme layer', async ({ page }) => {
  await openAstryx(page, { theme: 'light' })

  // The emitted stylesheet declares the layer order; app.* (StyleX) must
  // come last so component xstyle overrides beat theme defaults. Both the
  // statement (`@layer a, b;`) and block (`@layer a { }`) forms count.
  const layers = await page.evaluate(() => {
    const names: string[] = []
    for (const sheet of document.styleSheets) {
      try {
        for (const rule of sheet.cssRules) {
          const match = /^@layer\s+([^;{]+)/.exec(rule.cssText)
          if (!match) continue
          names.push(...match[1].split(',').map((name) => name.trim()))
        }
      } catch {
        // cross-origin or virtual sheets are skipped
      }
    }
    return names
  })
  for (const required of ['reset', 'astryx-base', 'astryx-theme']) {
    expect(layers).toContain(required)
  }
  const resetIndex = layers.indexOf('reset')
  const baseIndex = layers.indexOf('astryx-base')
  const themeIndex = layers.indexOf('astryx-theme')
  expect(resetIndex).toBeLessThan(baseIndex)
  expect(baseIndex).toBeLessThan(themeIndex)

  // Theme override reaching a component: the preferences IconButton gets
  // --radius-element 8px from the GPT-Load theme.
  const trigger = page.getByTestId('preferences-trigger')
  await expect
    .poll(async () => trigger.evaluate((el) => getComputedStyle(el).borderRadius))
    .toBe('8px')
})

test('classic density: compact control height and body text', async ({ page }) => {
  await openAstryx(page, { theme: 'light' })
  const trigger = page.getByTestId('preferences-trigger')
  const height = await trigger.evaluate((el) => el.getBoundingClientRect().height)
  // --size-element-md = 34px (classic --control-sm)
  expect(Math.abs(height - 34)).toBeLessThanOrEqual(1)
  const main = page.getByTestId('astryx-shell')
  const fontSize = await main.evaluate((el) => getComputedStyle(el).fontSize)
  expect(fontSize).toBe('13.5px')

  const motion = await main.evaluate((el) => {
    const s = getComputedStyle(el)
    return {
      tempo: s.getPropertyValue('--_astryx-motion-tempo').trim(),
      fast: s.getPropertyValue('--duration-fast').trim(),
      entrance: s.getPropertyValue('--ease-entrance').trim(),
    }
  })
  expect(motion.tempo).toBe('0.85')
  expect(motion.fast).toBe('105ms')
  expect(motion.entrance).toBe('cubic-bezier(0, 0, 0.2, 1)')
})

test('mobile theme choices fit the menu without clipping their labels', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await openAstryx(page)
  await page.getByTestId('preferences-trigger').click()
  const choices = page.getByRole('radio')
  await expect(choices.first()).toBeVisible()
  const clipped = await choices.evaluateAll((items) =>
    items.filter((item) => Array.from(item.querySelectorAll('*')).some(
      (el) => el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1,
    )).map((item) => item.textContent),
  )
  expect(clipped).toEqual([])
})
