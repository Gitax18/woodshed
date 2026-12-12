import type { ReactNode } from 'react'

function Icon({ children, size = 20 }: { children: ReactNode; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  )
}

export const PlayIcon = ({ size }: { size?: number }) => (
  <Icon size={size}>
    <path d="M7.5 4.8v14.4L19 12Z" fill="currentColor" />
  </Icon>
)
export const PauseIcon = ({ size }: { size?: number }) => (
  <Icon size={size}>
    <path d="M8.5 5v14M15.5 5v14" strokeWidth="3.5" />
  </Icon>
)
export const PlusIcon = () => (
  <Icon size={18}>
    <path d="M12 5v14M5 12h14" />
  </Icon>
)
export const TrashIcon = () => (
  <Icon size={18}>
    <path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />
  </Icon>
)
export const BackIcon = () => (
  <Icon size={18}>
    <path d="M19 12H5M11 6l-6 6 6 6" />
  </Icon>
)
export const UploadIcon = () => (
  <Icon size={28}>
    <path d="M12 16V4M7 9l5-5 5 5M4 20h16" />
  </Icon>
)
