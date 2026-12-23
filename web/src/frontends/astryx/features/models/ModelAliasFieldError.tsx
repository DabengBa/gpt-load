import * as stylex from '@stylexjs/stylex'
import { IconButton, Tooltip, Icon } from '@astryxdesign/core'
import { CircleAlert } from 'lucide-react'

import { styles } from './model-alias-editor-styles'

/** CompactFieldError contract: positioned danger indicator (tooltip) + a
 *  visually-hidden error node the control references via aria-describedby. */
export function FieldError({ id, error }: { id: string; error: string }) {
  return (
    <>
      <Tooltip content={error}>
        <IconButton
          variant="ghost"
          size="sm"
          tabIndex={-1}
          label={error}
          icon={<Icon icon={CircleAlert} size="sm" />}
          xstyle={styles.errorIndicator}
        />
      </Tooltip>
      <span id={`${id}-error`} {...stylex.props(styles.srOnly)}>
        {error}
      </span>
    </>
  )
}
