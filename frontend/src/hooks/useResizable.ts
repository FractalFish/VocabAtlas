import { useState, useRef, MouseEvent as ReactMouseEvent } from 'react'

export function useResizable(
  storageKey: string,
  defaultVw: number,
  side: 'left' | 'right',
  min = 180,
  max = 480,
) {
  const [width, setWidth] = useState(() => {
    const stored = localStorage.getItem(storageKey)
    if (stored) return Math.min(max, Math.max(min, parseInt(stored, 10)))
    return Math.min(max, Math.max(min, Math.round(window.innerWidth * defaultVw)))
  })

  const sidebarRef = useRef<HTMLElement | null>(null)

  const handleMouseDown = (e: ReactMouseEvent) => {
    e.preventDefault()
    const el = sidebarRef.current
    const startX = e.clientX
    const startWidth = el ? parseInt(el.style.width, 10) || width : width
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'

    const onMove = (ev: MouseEvent) => {
      if (!el) return
      const delta = side === 'left' ? ev.clientX - startX : startX - ev.clientX
      const w = Math.min(max, Math.max(min, startWidth + delta))
      el.style.width = `${w}px`
      el.style.minWidth = `${w}px`
    }

    const onUp = () => {
      const el = sidebarRef.current
      const currentWidth = el ? parseInt(el.style.width, 10) || width : width
      const final = Math.min(max, Math.max(min, currentWidth))
      setWidth(final)
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      localStorage.setItem(storageKey, String(final))
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
    }

    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
  }

  return { width, sidebarRef, handleMouseDown }
}