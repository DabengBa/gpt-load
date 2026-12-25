import { Icon, IconButton, Text, Tooltip, VisuallyHidden } from '@astryxdesign/core'
import { CircleAlert } from 'lucide-react'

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
          icon={<Icon icon={CircleAlert} size="sm" color="error" />}
        />
      </Tooltip>
      <VisuallyHidden>
        <Text as="span" type="inherit" id={`${id}-error`}>
          {error}
        </Text>
      </VisuallyHidden>
    </>
  )
}
