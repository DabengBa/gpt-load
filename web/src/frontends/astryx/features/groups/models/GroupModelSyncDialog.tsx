import {
  Badge,
  Button,
  Card,
  Code,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  ScrollableArea,
  SegmentedControl,
  SegmentedControlItem,
  Stack,
  Text,
} from '@astryxdesign/core'

import type { ModelCandidate } from '@shared/control/resources/providers'
import type {
  ModelDraftItem,
  ModelNameConflict,
  ModelSyncMode,
} from '@shared/domain/groups/models/model-diff'
import { useT } from '../../../app/i18n'
import type { MessageId } from '@shared/i18n/message-ids'
import { InlineNotice } from '../../../components/InlineNotice'

const previewLimit = 40

/**
 * Classic features/groups/models/GroupModelSyncDialog.vue — preview + mode
 * picker for reconciling the saved model list with discovered candidates.
 */
export function GroupModelSyncDialog({
  open,
  mode,
  additions,
  removals,
  conflicts,
  pending,
  error,
  onOpenChange,
  onModeChange,
  onConfirm,
}: {
  open: boolean
  mode: ModelSyncMode
  additions: readonly ModelCandidate[]
  removals: readonly ModelDraftItem[]
  conflicts: readonly ModelNameConflict[]
  pending: boolean
  error: string
  onOpenChange: (open: boolean) => void
  onModeChange: (mode: ModelSyncMode) => void
  onConfirm: () => void
}) {
  const t = useT()

  const showAdditions = mode === 'add' || mode === 'full'
  const showRemovals = mode === 'cleanup' || mode === 'full'
  const activeAdditions = showAdditions ? additions : []
  const activeRemovals = showRemovals ? removals : []
  const additionPreview = activeAdditions.slice(0, previewLimit)
  const removalPreview = activeRemovals.slice(0, previewLimit)
  const additionRemainder = activeAdditions.length - additionPreview.length
  const removalRemainder = activeRemovals.length - removalPreview.length
  const changeCount = activeAdditions.length + activeRemovals.length
  const conflictNames = conflicts.map(({ client_model }) => client_model).join(', ')

  function setMode(value: string): void {
    if (value === 'cleanup' || value === 'add' || value === 'full') onModeChange(value)
  }

  return (
    <Dialog isOpen={open} onOpenChange={onOpenChange} width={520}>
      <Layout
        header={
          <DialogHeader
            title={t('group.modelEditor.sync.title')}
            subtitle={t('group.modelEditor.sync.description')}
            onOpenChange={onOpenChange}
            hasDivider
          />
        }
        content={
          <LayoutContent>
            <Stack direction="vertical" gap={3}>
              <SegmentedControl
                layout="fill"
                value={mode}
                label={t('group.modelEditor.sync.modeLabel')}
                size="sm"
                isDisabled={pending}
                onChange={setMode}
              >
                <SegmentedControlItem
                  value="full"
                  label={t('group.modelEditor.sync.mode.full' as MessageId)}
                />
                <SegmentedControlItem
                  value="cleanup"
                  label={t('group.modelEditor.sync.mode.cleanup' as MessageId)}
                />
                <SegmentedControlItem
                  value="add"
                  label={t('group.modelEditor.sync.mode.add' as MessageId)}
                />
              </SegmentedControl>

              <Stack direction="vertical" gap={3}>
                {showAdditions && (
                  <Card padding={3}>
                    <Stack as="section" direction="vertical" gap={2}>
                      <Stack direction="horizontal" align="center" gap={2}>
                        <Badge
                          variant="success"
                          label={t('group.modelEditor.sync.additions', {
                            count: activeAdditions.length,
                          })}
                        />
                      </Stack>
                      {additionPreview.length ? (
                        <ScrollableArea
                          height={150}
                          label={t('group.modelEditor.sync.additions', {
                            count: activeAdditions.length,
                          })}
                        >
                          <Stack as="ul" direction="vertical" gap={1}>
                            {additionPreview.map((candidate) => (
                              <Stack as="li" key={candidate.id} direction="horizontal" align="center" gap={1}>
                                <Code>{candidate.id}</Code>
                              </Stack>
                            ))}
                          </Stack>
                        </ScrollableArea>
                      ) : (
                        <Text as="span" type="supporting" color="secondary">
                          {t('group.modelEditor.sync.noAdditions')}
                        </Text>
                      )}
                      {additionRemainder > 0 && (
                        <Text as="span" type="supporting" color="secondary">
                          {t('group.modelEditor.sync.more', { count: additionRemainder })}
                        </Text>
                      )}
                    </Stack>
                  </Card>
                )}

                {showRemovals && (
                  <Card padding={3}>
                    <Stack as="section" direction="vertical" gap={2}>
                      <Stack direction="horizontal" align="center" gap={2}>
                        <Badge
                          variant="error"
                          label={t('group.modelEditor.sync.removals', {
                            count: activeRemovals.length,
                          })}
                        />
                      </Stack>
                      {removalPreview.length ? (
                        <ScrollableArea
                          height={150}
                          label={t('group.modelEditor.sync.removals', {
                            count: activeRemovals.length,
                          })}
                        >
                          <Stack as="ul" direction="vertical" gap={1}>
                            {removalPreview.map((model) => (
                              <Stack as="li" key={model.key} direction="horizontal" align="center" gap={1}>
                                <Code>{model.id}</Code>
                                {model.alias_enabled && (
                                  <>
                                    <Text as="span" type="supporting" aria-hidden="true">
                                      →
                                    </Text>
                                    <Code>{model.alias}</Code>
                                  </>
                                )}
                              </Stack>
                            ))}
                          </Stack>
                        </ScrollableArea>
                      ) : (
                        <Text as="span" type="supporting" color="secondary">
                          {t('group.modelEditor.sync.noRemovals')}
                        </Text>
                      )}
                      {removalRemainder > 0 && (
                        <Text as="span" type="supporting" color="secondary">
                          {t('group.modelEditor.sync.more', { count: removalRemainder })}
                        </Text>
                      )}
                    </Stack>
                  </Card>
                )}
              </Stack>

              {conflicts.length > 0 && (
                <InlineNotice tone="danger">
                  {t('group.modelEditor.sync.conflict', { names: conflictNames })}
                </InlineNotice>
              )}
              {error !== '' && <InlineNotice tone="danger">{error}</InlineNotice>}
            </Stack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <Button
              variant="secondary"
              size="sm"
              label={t('common.cancel')}
              isDisabled={pending}
              onClick={() => onOpenChange(false)}
            />
            <Button
              variant={activeRemovals.length ? 'destructive' : 'primary'}
              size="sm"
              isLoading={pending}
              isDisabled={changeCount === 0 || conflicts.length > 0}
              label={t('group.modelEditor.sync.confirm')}
              onClick={onConfirm}
            />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}
