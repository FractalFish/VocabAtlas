import { useRef, useEffect } from 'react'

export interface SliderProps {
  min: number
  max: number
  step: number
  value: number
  onChange: (value: number) => void
  label: string
  hint?: string
  formatValue?: (value: number) => string
  className?: string
}

export function Slider({
  min,
  max,
  step,
  value,
  onChange,
  label,
  hint,
  formatValue,
  className,
}: SliderProps) {
  const rangeRef = useRef<HTMLInputElement>(null)
  const displayValue = formatValue ? formatValue(value) : null
  const minLabel = formatValue ? formatValue(min) : String(min)
  const maxLabel = formatValue ? formatValue(max) : String(max)

  useEffect(() => {
    const el = rangeRef.current
    if (!el) return
    const handler = (e: WheelEvent) => {
      if (document.activeElement !== el) return
      e.preventDefault()
      const dir = e.deltaY < 0 ? 1 : -1
      const decimals = Math.max(0, (String(step).split('.')[1] ?? '').length)
      const raw = value + dir * step
      const clamped = Math.min(max, Math.max(min, raw))
      onChange(parseFloat(clamped.toFixed(decimals + 2)))
    }
    el.addEventListener('wheel', handler, { passive: false })
    return () => el.removeEventListener('wheel', handler)
  }, [value, step, min, max, onChange])

  const handleNumberChange = (raw: string) => {
    const v = parseFloat(raw)
    if (!isNaN(v)) onChange(Math.min(max, Math.max(min, v)))
  }

  return (
    <div className={`pipeline-field pipeline-slider${className ? ` ${className}` : ''}`}>
      <div className="pipeline-slider-header">
        <span className="pipeline-slider-label">{label}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
          {displayValue && <span className="pipeline-slider-value">{displayValue}</span>}
          <input
            type="number"
            className="pipeline-slider-number-input"
            value={value}
            min={min}
            max={max}
            step={step}
            onChange={(e) => handleNumberChange(e.target.value)}
            onBlur={(e) => handleNumberChange(e.target.value)}
          />
        </div>
      </div>
      <input
        ref={rangeRef}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="pipeline-slider-range">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
      {hint && <p className="pipeline-hint">{hint}</p>}
    </div>
  )
}
