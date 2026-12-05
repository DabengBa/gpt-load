import * as stylex from '@stylexjs/stylex'
import {
  Button,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
} from '@astryxdesign/core'
import type { useNewGroupImport } from './NewGroupImport'
import { styles } from './newGroupImportStyles'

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
            <div {...stylex.props(styles.conflictGroups)}>
              {conflict?.groups.map((group) => (
                <div key={group.id} {...stylex.props(styles.conflictGroup)}>
                  <div>
                    <strong>{`#${group.id} · ${group.name}`}</strong>
                    <span {...stylex.props(styles.conflictHelp)}>
                      {t('import.conflict.manageHelp')}
                    </span>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    isDisabled={mutationPending}
                    label={t('import.conflict.manage')}
                    onClick={() => void manageGroup(group.id)}
                  />
                </div>
              ))}
            </div>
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
