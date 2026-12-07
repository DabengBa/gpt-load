import { expect, test } from '@playwright/test'

import { mockGroupModels } from './fixtures/group-models-mock'

test.setTimeout(120_000)

test('model alias editor keeps native draft, focus, group and Astryx input contracts', async ({
  page,
}) => {
  const { puts } = await mockGroupModels(page, {
    models: [
      { id: 'gpt-5.2', alias: '', alias_enabled: false },
      {
        id: 'gpt-5.2-variant',
        alias: '',
        alias_enabled: false,
        name: 'GPT-5.2',
        weight: 2,
        priority: 3,
      },
    ],
  })
  await page.goto('/groups/1?tab=models', { waitUntil: 'load' })

  const table = page.getByTestId('ledger-record-list')
  await expect(table).toBeVisible({ timeout: 60_000 })
  const rows = table.getByTestId('model-alias-editor__record')
  await expect(rows).toHaveCount(2)

  const id = page.locator('[data-model-id-index="0"]')
  const alias = page.locator('[data-alias-input-index="0"]')
  const weight = page.locator('[data-model-weight-index="0"]')
  const priority = page.locator('[data-model-priority-index="0"]')

  for (const input of [id, alias, weight, priority]) {
    await expect(input.locator('xpath=..')).toHaveClass(/astryx-text-input/)
    await expect(input).toHaveAttribute('aria-label', /.+/)
  }
  await expect(id).toHaveAccessibleName('Model ID')
  await expect(alias).toHaveAccessibleName('Client alias for gpt-5.2')
  await expect(weight).toHaveAccessibleName('Weight')
  await expect(priority).toHaveAccessibleName('Priority')
  await expect(id).toHaveJSProperty('value', 'gpt-5.2')
  await expect(alias).toHaveJSProperty('value', '')
  await expect(weight).toHaveJSProperty('value', '1')
  await expect(priority).toHaveJSProperty('value', '1')

  await id.fill('gpt-5.2-draft')
  await alias.fill('  public-draft  ')
  await weight.fill('')
  await priority.fill('')

  await page.getByRole('button', { name: 'Save settings', exact: true }).click()
  await expect
    .poll(() => {
      const body = puts.at(-1) as { models?: Array<{ id?: string }> } | undefined
      const saved = body?.models?.find((model) => model.id === 'gpt-5.2-draft') as
        | {
            alias?: string
            alias_enabled?: boolean
            weight?: number | null
            priority?: number | null
          }
        | undefined
      return {
        found: saved != null,
        alias: saved?.alias,
        aliasEnabled: saved?.alias_enabled,
        weight: saved?.weight ?? null,
        priority: saved?.priority ?? null,
      }
    })
    .toEqual({
      found: true,
      alias: 'public-draft',
      aliasEnabled: true,
      weight: null,
      priority: null,
    })

  await weight.fill('-1')
  await expect(weight).toHaveAttribute('aria-invalid', 'true')
  const describedBy = await weight.getAttribute('aria-describedby')
  expect(describedBy).toContain(`${await weight.getAttribute('id')}-error`)
  await expect(
    page.getByRole('alert').getByText('Weight must be an integer between 0 and 100 before saving'),
  ).toBeVisible()
  await weight.focus()
  await weight.blur()
  await expect(weight).toHaveJSProperty('value', '-1')

  await page.getByRole('button', { name: 'Discard', exact: true }).click()
  await expect(weight).not.toHaveAttribute('aria-invalid', 'true')
  await expect(weight).toHaveJSProperty('value', '1')
})
