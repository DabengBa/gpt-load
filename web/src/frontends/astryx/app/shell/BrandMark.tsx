const BRAND_MARK_DATA_URI =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cg transform='rotate(45 12 12)' fill='%233155ef'%3E%3Cpath d='M4 6.6H8V16H14.4V20H4Z'/%3E%3Cpath d='M20 17.4H16V8H9.6V4H20Z'/%3E%3C/g%3E%3C/svg%3E"

export function BrandMark({ size = 24, label }: { size?: number | string; label?: string }) {
  return (
    <img
      src={BRAND_MARK_DATA_URI}
      width={size}
      height={size}
      alt={label ?? ''}
      aria-hidden={label ? undefined : true}
    />
  )
}
