/** The Woodshed mark: a shed with a waveform standing in it. */
export function Mark({ size = 32 }: { size?: number }) {
  return (
    <svg className="mark-logo" width={size} height={size} viewBox="0 0 40 40" aria-hidden="true">
      <path
        className="mark-shed"
        d="M18.1 3.4a3 3 0 0 1 3.8 0l13.9 11.4a3 3 0 0 1 1.1 2.3V34a3 3 0 0 1-3 3H6.1a3 3 0 0 1-3-3V17.1a3 3 0 0 1 1.1-2.3Z"
      />
      <path className="mark-wave" d="M10 28v-4M15 31v-10M20 33V15M25 31v-10M30 28v-4" />
    </svg>
  )
}
