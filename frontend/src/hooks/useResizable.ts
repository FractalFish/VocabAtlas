import { useState, useRef, MouseEvent as ReactMouseEvent, useEffect } from 'react'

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
  const isDragging = useRef(false)

  // Cleanup on unmount - prevents leaks
  useEffect(() => {
    const cleanup = () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
    }
    window.addEventListener('blur', cleanup)
    return () => {
      window.removeEventListener('blur', cleanup)
      cleanup()
    }
  }, [])

  const handleMouseDown = (e: ReactMouseEvent) => {
    e.preventDefault()
    isDragging.current = true
    const el = sidebarRef.current
    if (!el) return
    
    const startX = e.clientX
    const startWidth = width
    
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'

    const onMove = (ev: MouseEvent) => {
      if (!el || !isDragging.current) return
      const delta = side === 'left' ? ev.clientX - startX : startX - ev.clientX
      const w = Math.min(max, Math.max(min, startWidth + delta))
      // Update state during drag (React will re-render)
      setWidth(w)
    }

    const onUp = () => {
      if (!isDragging.current) return
      isDragging.current = false
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      // Persist the actual element width (not the possibly-stale `width` closure)
      // Rationale: React state updates are asynchronous, so the `width` variable
      // captured by this closure may not reflect the final size after dragging.
      // Reading the element's offsetWidth ensures we store the true pixel width.
      try {
        const finalW = el.offsetWidth || width
        localStorage.setItem(storageKey, String(Math.round(finalW)))
      } catch (e) {
        // Fallback to state value if element measurement fails
        localStorage.setItem(storageKey, String(width))
      }
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
    }

    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
  }

  return { width, sidebarRef, handleMouseDown, isDragging }
}