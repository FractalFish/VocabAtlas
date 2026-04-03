import { useEffect, useCallback, useRef } from 'react'
import { useStore } from '../hooks/useStore'
import './VisualizationControls.css'

// Default values for reset
const DEFAULT_PARAMS = {
  nodeSize: 0.03,
  linkThickness: 2,
  textOpacity: 1.0,
  labelFadeDistance: 30,
  lodDistances: [0, 10, 25, 50] as [number, number, number, number]
}

// Preset configurations
const PRESETS = {
  Overview: {
    nodeSize: 0.02,
    linkThickness: 1,
    textOpacity: 0.7,
    labelFadeDistance: 50,
    lodDistances: [0, 20, 40, 60] as [number, number, number, number]
  },
  Detail: {
    nodeSize: 0.08,
    linkThickness: 4,
    textOpacity: 1.0,
    labelFadeDistance: 20,
    lodDistances: [0, 5, 15, 30] as [number, number, number, number]
  },
  Balanced: {
    nodeSize: 0.04,
    linkThickness: 2,
    textOpacity: 0.9,
    labelFadeDistance: 35,
    lodDistances: [0, 10, 25, 50] as [number, number, number, number]
  }
}

// Custom hook for debouncing callbacks
function useDebouncedCallback<T extends (...args: any[]) => any>(
  callback: T,
  delay: number
): (...args: Parameters<T>) => void {
  const callbackRef = useRef(callback)
  useEffect(() => {
    callbackRef.current = callback
  }, [callback])

  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  // Cleanup timeout on unmount
  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current)
      }
    }
  }, [])

  return useCallback(
    (...args: Parameters<T>) => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current)
      }
      timeoutRef.current = setTimeout(() => {
        callbackRef.current(...args)
      }, delay)
    },
    [delay]
  )
}

interface SliderControlProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  formatValue?: (value: number) => string
}

function SliderControl({ 
  label, 
  value, 
  min, 
  max, 
  step, 
  onChange, 
  formatValue = (v) => v.toFixed(2) 
}: SliderControlProps) {
  return (
    <div className="slider-control">
      <div className="slider-header">
        <label className="slider-label">{label}</label>
        <span className="slider-value">{formatValue(value)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="slider-input"
        aria-label={label}
      />
    </div>
  )
}

export default function VisualizationControls() {
  const { 
    visualizationParams, 
    setNodeSize, 
    setLinkThickness, 
    setTextOpacity, 
    setLabelFadeDistance, 
    setLodDistances,
    setVisualizationParams 
  } = useStore()

  // Debounced setters (100ms)
  const debouncedSetNodeSize = useDebouncedCallback(setNodeSize, 100)
  const debouncedSetLinkThickness = useDebouncedCallback(setLinkThickness, 100)
  const debouncedSetTextOpacity = useDebouncedCallback(setTextOpacity, 100)
  const debouncedSetLabelFadeDistance = useDebouncedCallback(setLabelFadeDistance, 100)
  const debouncedSetLodDistances = useDebouncedCallback(setLodDistances, 100)

  const handleReset = () => {
    setVisualizationParams(DEFAULT_PARAMS)
  }

  const handlePreset = (presetName: keyof typeof PRESETS) => {
    setVisualizationParams(PRESETS[presetName])
  }

  // Keyboard shortcuts for presets
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      // Ignore if user is typing in an input or textarea
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) {
        return
      }

      switch (event.key) {
        case '1':
          handlePreset('Overview')
          break
        case '2':
          handlePreset('Detail')
          break
        case '3':
          handlePreset('Balanced')
          break
        default:
          break
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [])

  return (
    <div className="visualization-controls">
      <section className="control-section">
        <h3>Visualization Presets</h3>
        <p className="shortcut-hint">Keyboard shortcuts: 1 (Overview), 2 (Detail), 3 (Balanced)</p>
        <div className="preset-buttons">
          {Object.keys(PRESETS).map((presetName) => (
            <button
              key={presetName}
              type="button"
              className="preset-btn"
              onClick={() => handlePreset(presetName as keyof typeof PRESETS)}
              aria-label={`Apply ${presetName} preset`}
            >
              {presetName}
            </button>
          ))}
        </div>
      </section>

      <section className="control-section">
        <h3>Node & Link Settings</h3>
        <SliderControl
          label="Node Size"
          value={visualizationParams.nodeSize}
          min={0.01}
          max={0.2}
          step={0.01}
          onChange={debouncedSetNodeSize}
          formatValue={(v) => v.toFixed(2)}
        />
        <SliderControl
          label="Link Thickness"
          value={visualizationParams.linkThickness}
          min={1}
          max={10}
          step={0.5}
          onChange={debouncedSetLinkThickness}
          formatValue={(v) => v.toFixed(1)}
        />
      </section>

      <section className="control-section">
        <h3>Text & Labels</h3>
        <SliderControl
          label="Text Opacity"
          value={visualizationParams.textOpacity}
          min={0}
          max={1}
          step={0.05}
          onChange={debouncedSetTextOpacity}
          formatValue={(v) => v.toFixed(2)}
        />
        <SliderControl
          label="Label Fade Distance"
          value={visualizationParams.labelFadeDistance}
          min={10}
          max={100}
          step={5}
          onChange={debouncedSetLabelFadeDistance}
          formatValue={(v) => v.toFixed(0)}
        />
      </section>

      <section className="control-section">
        <h3>Level of Detail (LOD)</h3>
        <p className="hint">Distance thresholds for each LOD level</p>
        {visualizationParams.lodDistances.map((distance, index) => (
          <SliderControl
            key={`lod-${index}`}
            label={`LOD Level ${index}`}
            value={distance}
            min={0}
            max={100}
            step={5}
            onChange={(value) => {
              const newDistances = [...visualizationParams.lodDistances] as [number, number, number, number]
              newDistances[index] = value
              debouncedSetLodDistances(newDistances)
            }}
            formatValue={(v) => v.toFixed(0)}
          />
        ))}
      </section>

      <section className="control-section">
        <button
          type="button"
          className="reset-btn"
          onClick={handleReset}
          aria-label="Reset all visualization parameters to defaults"
        >
          Reset to Defaults
        </button>
      </section>
    </div>
  )
}