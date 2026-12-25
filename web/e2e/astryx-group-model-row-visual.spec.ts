import { expect, test } from '@playwright/test'

import { mockGroupFingerprint } from './fixtures/group-fingerprint-mock'

for (const width of [1440, 375]) {
  test(`existing model ID looks editable at rest at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await mockGroupFingerprint(page)
    await page.goto('/groups/1?tab=models')
    await page.mouse.move(0, 0)

    const row = page.getByTestId('model-alias-editor__record').first()
    const id = row.getByRole('textbox', { name: 'Model ID', exact: true })
    const transparent = 'rgba(0, 0, 0, 0)'
    await expect(id).toHaveValue('gpt-5.4')
    await expect(id).toBeEditable()
    await expect(id).not.toBeFocused()
    const idControl = id.locator('..')
    await expect(idControl).toHaveCSS('border-top-style', 'solid')
    await expect(idControl).not.toHaveCSS('border-top-color', transparent)
    await expect(idControl).not.toHaveCSS('background-color', transparent)

    if (width === 375) {
      const remove = row.getByRole('button', { name: 'Remove model gpt-5.4' })
      const [inputBox, removeBox] = await Promise.all([id.boundingBox(), remove.boundingBox()])
      expect(inputBox!.y + inputBox!.height).toBeLessThan(removeBox!.y)
    }

    for (const name of ['Client alias for gpt-5.4', 'Weight', 'Priority']) {
      const field = row.getByRole('textbox', { name, exact: true })
      await expect(field.locator('..')).toHaveCSS('border-top-color', transparent)
      await expect(field.locator('..')).toHaveCSS('background-color', transparent)
    }
  })
}

for (const width of [1440, 900, 375]) {
  test(`test alias has its own aligned column at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 900 })
    await mockGroupFingerprint(page)
    await page.goto('/groups/1?tab=models')
    const table = page.getByRole('table', { name: 'Current Group models' })
    const row = table.getByTestId('model-alias-editor__record').first()
    const cells = row.getByRole('cell')
    await expect(cells).toHaveCount(8)
    await expect(cells.nth(1).getByLabel('Client alias for gpt-5.4')).toBeVisible()
    await expect(cells.nth(2).getByTestId('group-models__test-alias')).toHaveText('a4g233')
    await expect(
      cells.nth(3).getByRole('combobox', { name: 'Reasoning policy for gpt-5.4' }),
    ).toBeVisible()
    await expect(cells.nth(3).getByLabel('Enable model gpt-5.4')).toBeChecked()
    await expect(cells.nth(4).getByLabel('Weight')).toBeVisible()
    await expect(cells.nth(5).getByLabel('Priority')).toBeVisible()
    await expect(cells.nth(6).getByText('Configured', { exact: true })).toBeVisible()
    await expect(cells.nth(7).getByRole('link', { name: 'Schedule' })).toBeVisible()
    await expect(cells.nth(7).getByRole('button', { name: 'Remove model gpt-5.4' })).toBeVisible()
    if (width > 860) {
      const headers = table.getByRole('columnheader')
      await expect(headers).toHaveCount(7)
      await expect(headers).toHaveText([
        'Model ID',
        'Client alias',
        'Test alias',
        'Reasoning policy',
        'Weight',
        'Priority',
        'Scheduling / pricing',
      ])
      await expect(headers.nth(6)).not.toHaveAttribute('aria-label', 'Remove')
      await expect(table.getByRole('columnheader', { name: 'Remove', exact: true })).toHaveCount(0)
      const headerStyles = await headers.evaluateAll((items) =>
        items.map((item) => getComputedStyle(item).whiteSpace),
      )
      expect(headerStyles.every((value) => value === 'nowrap')).toBe(true)
      const headerBoxes = await headers.evaluateAll((items) =>
        items.map((item) => {
          const box = item.getBoundingClientRect()
          return { x: box.x, width: box.width }
        }),
      )
      const cellBoxes = await cells.evaluateAll((items) =>
        items.map((item) => {
          const box = item.getBoundingClientRect()
          return { x: box.x, width: box.width }
        }),
      )
      for (let i = 0; i < headerBoxes.length; i++) {
        expect(Math.abs(headerBoxes[i].x - cellBoxes[i].x)).toBeLessThan(1)
        expect(Math.abs(headerBoxes[i].width - cellBoxes[i].width)).toBeLessThan(1)
      }
      const headerRow = table.getByTestId('ledger-record-list__header')
      const borders = await Promise.all([
        headers.first().evaluate((element) => getComputedStyle(element).borderBottomWidth),
        row.evaluate((element) => getComputedStyle(element).borderTopWidth),
      ])
      expect(borders).toEqual(['1px', '0px'])
      const [headerRect, rowRect] = await Promise.all([headerRow.boundingBox(), row.boundingBox()])
      expect(Math.abs(headerRect!.y + headerRect!.height - rowRect!.y)).toBeLessThan(1)
    } else {
      // Narrow layouts scroll the native table; labels stay in the header row.
      for (const [index, label] of [[2, 'Test alias'], [4, 'Weight'], [5, 'Priority']] as const) {
        const cell = cells.nth(index)
        await cell.scrollIntoViewIfNeeded()
        const header = table.getByRole('columnheader', { name: label, exact: true })
        await expect(header).toBeInViewport()
        const labelBox = await header.boundingBox()
        const valueBox = await cell.boundingBox()
        expect(labelBox!.y + labelBox!.height).toBeLessThanOrEqual(valueBox!.y + 1)
        expect(Math.abs(labelBox!.x - valueBox!.x)).toBeLessThan(1)
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      )
    }
    const aliasInput = cells.nth(1).getByLabel('Client alias for gpt-5.4')
    await aliasInput.focus()
    await expect(aliasInput).toBeFocused()
    await page.keyboard.press('Tab')
    await expect(
      cells.nth(3).getByRole('combobox', { name: 'Reasoning policy for gpt-5.4' }),
    ).toBeFocused()
    await page.screenshot({
      path: testInfo.outputPath(`model-columns-${width}.png`),
      fullPage: true,
    })
  })

  test(`model row keeps coherent actions and numeric alignment at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await mockGroupFingerprint(page)
    await page.goto('/groups/1?tab=models')
    const row = page.getByTestId('model-alias-editor__record').first()
    await expect(row).toBeVisible()
    const actions = [
      row.getByRole('link', { name: 'Schedule' }),
      row.getByRole('button', { name: 'Probe', exact: true }),
      row.getByRole('button', { name: 'Fingerprint', exact: true }),
      row.getByRole('button', { name: 'Remove model gpt-5.4' }),
    ]
    if (width !== 375) {
      const actionCell = row.getByRole('cell').last()
      await expect(actionCell.getByRole('link', { name: 'Schedule' })).toBeVisible()
      await expect(actionCell.getByRole('button', { name: 'Probe', exact: true })).toBeVisible()
      await expect(
        actionCell.getByRole('button', { name: 'Fingerprint', exact: true }),
      ).toBeVisible()
      await expect(actionCell.getByText('Configured', { exact: true })).toHaveCount(0)
    }
    const chrome = await Promise.all(
      actions.map((action) =>
        action.evaluate((element) => {
          const style = getComputedStyle(element)
          return { border: style.borderStyle, radius: style.borderRadius, height: style.height }
        }),
      ),
    )
    expect(chrome.every((style) => style.border === 'solid')).toBe(true)
    expect(new Set(chrome.map((style) => style.radius)).size).toBe(1)
    expect(new Set(chrome.slice(0, 3).map((style) => style.height)).size).toBe(1)
    expect(chrome[3].height).toBe(width === 375 ? '44px' : chrome[0].height)
    await expect(row.getByLabel('Weight')).toHaveCSS('font-variant-numeric', 'tabular-nums')
    await expect(row.getByLabel('Priority')).toHaveCSS('font-variant-numeric', 'tabular-nums')
    const badge = row.getByText('Configured', { exact: true })
    await expect(badge).toHaveCSS('color', 'rgb(26, 107, 63)')
    await expect(badge).toHaveCSS('background-color', 'rgb(230, 243, 236)')
    if (width === 375) {
      const viewport = await page.evaluate(() => document.documentElement.clientWidth)
      for (const action of actions) {
        const box = await action.boundingBox()
        expect(box && box.x >= 0 && box.x + box.width <= viewport).toBeTruthy()
      }
      await row.getByLabel('Client alias for gpt-5.4').focus()
      await expect(row.getByLabel('Client alias for gpt-5.4')).toBeFocused()
      await row.getByLabel('Client alias for gpt-5.4').fill('example-alias')
      const alias = await row.getByLabel('Client alias for gpt-5.4').boundingBox()
      expect(alias && alias.x >= 0 && alias.x + alias.width <= viewport).toBeTruthy()
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        viewport,
      )
    }
  })
}
