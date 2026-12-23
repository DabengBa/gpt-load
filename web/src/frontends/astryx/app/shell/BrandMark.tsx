import { HStack } from '@astryxdesign/core/HStack'
import * as stylex from '@stylexjs/stylex'

const BRAND_MARK_DATA_URI =
  'url("data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 24 24%27%3E%3Cg transform=%27rotate(45 12 12)%27 fill=%27%23000%27%3E%3Cpath d=%27M4 6.6H8V16H14.4V20H4Z%27/%3E%3Cpath d=%27M20 17.4H16V8H9.6V4H20Z%27/%3E%3C/g%3E%3C/svg%3E")'

const styles = stylex.create({
  mark: (dimension: number | string) => ({
    display: 'block',
    flexShrink: 0,
    width: dimension,
    height: dimension,
    backgroundColor: 'var(--color-action)',
    maskImage: BRAND_MARK_DATA_URI,
    maskPosition: 'center',
    maskRepeat: 'no-repeat',
    maskSize: 'contain',
  }),
})

export function BrandMark({ size = 24, label }: { size?: number | string; label?: string }) {
  return (
    <HStack
      as="span"
      xstyle={styles.mark(size)}
      role={label ? 'img' : undefined}
      aria-hidden={label ? undefined : 'true'}
      aria-label={label}
    />
  )
}
