import * as stylex from '@stylexjs/stylex'
import { Tooltip } from '@astryxdesign/core'
import { CircleAlert } from 'lucide-react'

import { styles } from './model-alias-editor-styles'

/** CompactFieldError contract: positioned danger indicator (tooltip) + a
 *  visually-hidden error node the control references via aria-describedby. */
export function FieldError({ id, error }: { id: string; error: string }) {
  return (
    <>
      <Tooltip content={error}>
        <button
          type="button"
          tabIndex={-1}
          aria-label={error}
          {...stylex.props(styles.errorIndicator)}
        >
          <CircleAlert size={15} aria-hidden />
        </button>
      </Tooltip>
      <span id={`${id}-error`} {...stylex.props(styles.srOnly)}>
        {error}
      </span>
    </>
  )
}
