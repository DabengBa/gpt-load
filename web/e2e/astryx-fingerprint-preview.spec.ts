import { expect, test } from '@playwright/test'
import { fingerprintSuccess, mockGroupFingerprint } from './fixtures/group-fingerprint-mock'

for (const viewport of [
  { name: 'desktop', width: 1440, height: 1100 },
  { name: 'mobile', width: 390, height: 844 },
]) {
  test(`capture actual fingerprint dialog: ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport)
    await mockGroupFingerprint(page)
    await page.addInitScript(() => localStorage.setItem('gpt-load.locale', 'zh-CN'))
    let unavailable = false
    await page.route('**/api/modeltrace-probe', async (route) => {
      const result = fingerprintSuccess()
      result.group_name = 'OpenAI · 演示分组'
      result.analysis.results[1]!.display_name =
        'gpt-5.6-sol-long-model-name-for-responsive-wrapping-verification'
      result.challenges = [1, 2, 3].map((index) => ({
        ...result.challenges[0]!,
        id: `probe-${index}-demo`,
        expected_count: 300,
        latency_ms: 12000 + index * 420,
      }))
      result.analysis.used_outputs = 3
      result.analysis.results[1]!.probability = 0.088
      result.analysis.results.push(
        ...Array.from({ length: 6 }, (_, index) => ({
          ...result.analysis.results[1]!,
          model: `extra-model-${index}`,
          display_name: `extra-model-${index}`,
        })),
      )
      if (unavailable) {
        result.challenges[1] = {
          ...result.challenges[1]!,
          outcome: 'failed',
          reason: 'timeout',
          status_code: null,
        }
      }
      const data = unavailable
        ? { ...result, analysis: null, failure: 'analysis_unavailable' }
        : result
      await route.fulfill({
        contentType: 'application/json',
        body: JSON.stringify({ code: 0, message: 'ok', data }),
      })
    })
    await page.goto('/groups/1?tab=models')
    const button = page.getByRole('button', { name: '指纹检测', exact: true })
    await expect(button).toBeEnabled({ timeout: 60000 })

    await button.click()
    const dialog = page.getByRole('dialog')
    await expect(dialog.getByText('91.2%', { exact: true }).first()).toBeVisible()

    const box = await dialog.boundingBox()
    expect(box).not.toBeNull()
    expect(box!.width).toBeLessThanOrEqual(Math.min(840, viewport.width - 16))
    expect(box!.height).toBeLessThanOrEqual(viewport.height - 16)
    const candidates = dialog.getByRole('group', { name: '候选模型' })
    await expect(candidates).toHaveAttribute('tabindex', '0')
    expect(await candidates.evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(true)
    await dialog.locator('[aria-expanded]').first().focus()
    await page.keyboard.press('Tab')
    await expect(candidates).toBeFocused()
    expect(await candidates.evaluate((el) => getComputedStyle(el).outlineStyle)).not.toBe('none')
    await page.keyboard.press('ArrowDown')
    await expect.poll(() => candidates.evaluate((el) => el.scrollTop)).toBeGreaterThan(0)
    await dialog.screenshot({
      path: testInfo.outputPath('success.png'),
    })
    expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
    await dialog.getByRole('button', { name: '关闭', exact: true }).last().click()
    unavailable = true
    await button.click()
    await expect(dialog.getByText(/检测器无法分析/)).toBeVisible()
    await dialog.screenshot({
      path: testInfo.outputPath('failure.png'),
    })
    expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
    await page.keyboard.press('Escape')
    await expect(dialog).not.toBeVisible()
    await expect(button).toBeFocused()
  })
}
