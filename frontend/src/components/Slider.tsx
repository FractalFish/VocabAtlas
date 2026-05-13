export interface SliderProps {
  /** Minimum value */
  min: number
  /** Maximum value */
  max: number
  /** Step increment */
  step: number
  /** Current value */
  value: number
  /** Change handler — receives parsed number */
  onChange: (value: number) => void
  /** Label displayed above the slider */
  label: string
  /** Hint text displayed below the slider */
  hint?: string
  /** Optional format function for the displayed value (default: identity) */
  formatValue?: (value: number) => string
  /** Optional className for the container */
  className?: string
}

/**
 * Reusable slider component used across pipeline steps.
 *
 * Renders a labelled range input with current value display,
 * min/max range labels, and an optional hint.
 */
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
  const displayValue = formatValue ? formatValue(value) : String(value)
  const minLabel = formatValue ? formatValue(min) : String(min)
  const maxLabel = formatValue ? formatValue(max) : String(max)

  return (
    <div className={`pipeline-field pipeline-slider${className ? ` ${className}` : ''}`}>
      <div className="pipeline-slider-header">
        <span className="pipeline-slider-label">{label}</span>
        <span className="pipeline-slider-value">{displayValue}</span>
      </div>
      <input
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
