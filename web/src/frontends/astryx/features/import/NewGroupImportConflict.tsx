import {
  Button,
  Card,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  Stack,
  StackItem,
  Text,
} from '@astryxdesign/core'
import type { useNewGroupImport } from './NewGroupImport'

type ConflictProps = Pick<
  ReturnType<typeof useNewGroupImport>,
  'conflict' | 'returnToEdit' | 't' | 'manageGroup' | 'submitSeparateGroup' | 'mutationPending'
>

export function NewGroupImportConflict({
  conflict,
  returnToEdit,
  t,
  manageGroup,
  submitSeparateGroup,
  mutationPending,
}: ConflictProps) {
  return (
    <Dialog
      isOpen={conflict !== null}
      onOpenChange={(open) => {
        if (!open && conflict !== null) returnToEdit()
      }}
      purpose={mutationPending ? 'required' : 'info'}
      width={520}
    >
      <Layout
        header={
          <DialogHeader
            title={t('import.conflict.title')}
            subtitle={t('import.conflict.description')}
            onOpenChange={(open) => {
              if (!open && conflict !== null) returnToEdit()
            }}
            hasDivider
          />
        }
        content={
          <LayoutContent>
            <Stack direction="vertical" gap={2}>
              {conflict?.groups.map((group) => (
                <Card key={group.id} padding={3}>
                  <Stack direction="horizontal" align="center" justify="between" gap={3} wrap="wrap">
                    <StackItem size="fill">
                      <Stack direction="vertical" gap={1}>
                        <strong>{`#${group.id} · ${group.name}`}</strong>
                        <Text as="span" type="supporting" color="secondary">
                          {t('import.conflict.manageHelp')}
                        </Text>
                      </Stack>
                    </StackItem>
                    <Button
                      variant="secondary"
                      size="sm"
                      isDisabled={mutationPending}
                      label={t('import.conflict.manage')}
                      onClick={() => void manageGroup(group.id)}
                    />
                  </Stack>
                </Card>
              ))}
            </Stack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <Button
              variant="secondary"
              size="sm"
              isDisabled={mutationPending}
              label={t('import.conflict.edit')}
              onClick={returnToEdit}
            />
            <Button
              size="sm"
              isLoading={mutationPending}
              isDisabled={mutationPending}
              label={t('import.conflict.separate')}
              onClick={() => void submitSeparateGroup()}
            />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}
