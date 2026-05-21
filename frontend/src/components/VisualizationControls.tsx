import { useEffect, useCallback, useRef, useState, memo } from 'react'
import { useStore, DEFAULT_VIS_PARAMS, DEFAULT_SCENE_PARAMS } from '../hooks/useStore'
import './VisualizationControls.css'

// Preset configurations
const PRESETS = {
  Overview: {
    nodeSize: 0.02,
    linkThickness: 1,
    textOpacity: 0.7,
    labelFadeDistance: 50,
  },
  Detail: {
    nodeSize: 0.08,
    linkThickness: 4,
    textOpacity: 1.0,
    labelFadeDistance: 20,
  },
  Balanced: {
    nodeSize: 0.04,
    linkThickness: 2,
    textOpacity: 0.9,
    labelFadeDistance: 35,
  }
}

// Background color presets
const BG_COLORS = [
  { name: 'Dark', value: '#1a1a1a' },
  { name: 'Darker', value: '#0d0d0d' },
  { name: 'Navy', value: '#0a1628' },
  { name: 'Charcoal', value: '#2d2d2d' },
]

interface SliderControlProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  formatValue?: (value: number) => string
}

/**
 * Slider with immediate visual feedback.
 * Updates display value on every drag movement, commits to store on release.
 */
function SliderControl({ 
  label, 
  value, 
  min, 
  max, 
  step, 
  onChange, 
  formatValue = (v) => v.toFixed(2) 
}: SliderControlProps) {
  // Local state for immediate visual feedback during drag
  const [localValue, setLocalValue] = useState(value)
  const isDragging = useRef(false)

  // Sync local value when external value changes (e.g., preset applied)
  useEffect(() => {
    if (!isDragging.current) {
      setLocalValue(value)
    }
  }, [value])

  const handleInput = (e: React.FormEvent<HTMLInputElement>) => {
    const newValue = parseFloat((e.target as HTMLInputElement).value)
    setLocalValue(newValue)
    // Also update store immediately for real-time 3D feedback
    onChange(newValue)
  }

  const handleMouseDown = () => {
    isDragging.current = true
  }

  const handleMouseUp = () => {
    isDragging.current = false
  }

  return (
    <div className="slider-control">
      <div className="slider-header">
        <label className="slider-label">{label}</label>
        <span className="slider-value">{formatValue(localValue)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={localValue}
        onInput={handleInput}
        onMouseDown={handleMouseDown}
        onMouseUp={handleMouseUp}
        onTouchStart={handleMouseDown}
        onTouchEnd={handleMouseUp}
        className="slider-input"
        aria-label={label}
      />
    </div>
  )
}

interface ToggleControlProps {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
}

function ToggleControl({ label, checked, onChange }: ToggleControlProps) {
  return (
    <label className="toggle-control">
      <span className="toggle-label">{label}</span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="toggle-input"
      />
      <span className="toggle-switch" />
    </label>
  )
}

function VisualizationControls() {
  const [panelOpen, setPanelOpen] = useState(false)
  const {
    visualizationParams,
    sceneParams,
    setNodeSize,
    setLinkThickness,
    setTextOpacity,
    setLabelFadeDistance,
    setVisualizationParams,
    setNodeOverlapSpread,
    setVocabSpread,
    setAutoRotate,
    setShowTopKAlternatives,
    setShowTopKOnInteractionOnly,
    setAutoRotateSpeed,
    setShowAxes,
    setShowGrid,
    setBackgroundColor,
    setAmbientIntensity,
    setFov,
    setSceneParams,
  } = useStore()

  const handleReset = useCallback(() => {
    setVisualizationParams(DEFAULT_VIS_PARAMS)
    setSceneParams(DEFAULT_SCENE_PARAMS)
  }, [setVisualizationParams, setSceneParams])

  const handlePreset = useCallback((presetName: keyof typeof PRESETS) => {
    setVisualizationParams(PRESETS[presetName])
  }, [setVisualizationParams])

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
        case 'r':
          setAutoRotate(!sceneParams.autoRotate)
          break
        case 'g':
          setShowGrid(!sceneParams.showGrid)
          break
        case 'a':
          setShowAxes(!sceneParams.showAxes)
          break
        default:
          break
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handlePreset, sceneParams.autoRotate, sceneParams.showGrid, sceneParams.showAxes, setAutoRotate, setShowGrid, setShowAxes])

  return (
    <div className="visualization-controls-overlay">
      <button
        className="visualization-controls-toggle"
        onClick={() => setPanelOpen(o => !o)}
        title="Toggle visualization controls"
      >
        <span>View Controls</span>
        <span>{panelOpen ? '▾' : '▸'}</span>
      </button>
      {!panelOpen ? null : (
    <div className="visualization-controls">
      <section className="control-section">
        <h3>Quick Presets</h3>
        <p className="shortcut-hint">Keys: 1 · 2 · 3</p>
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
        <h3>Camera</h3>
        <p className="shortcut-hint">R = rotate · scroll = zoom</p>
        <ToggleControl
          label="Auto-Rotate"
          checked={sceneParams.autoRotate}
          onChange={setAutoRotate}
        />
        {sceneParams.autoRotate && (
          <SliderControl
            label="Rotation Speed"
            value={sceneParams.autoRotateSpeed}
            min={0.1}
            max={5}
            step={0.1}
            onChange={setAutoRotateSpeed}
            formatValue={(v) => `${v.toFixed(1)}x`}
          />
        )}
        <SliderControl
          label="Field of View"
          value={sceneParams.fov}
          min={20}
          max={100}
          step={5}
          onChange={setFov}
          formatValue={(v) => `${v.toFixed(0)}°`}
        />
      </section>

      <section className="control-section">
        <h3>Scene</h3>
        <p className="shortcut-hint">G = grid · A = axes</p>
        <ToggleControl
          label="Show Grid"
          checked={sceneParams.showGrid}
          onChange={setShowGrid}
        />
        <ToggleControl
          label="Show Axes"
          checked={sceneParams.showAxes}
          onChange={setShowAxes}
        />
        <SliderControl
          label="Ambient Light"
          value={sceneParams.ambientIntensity}
          min={0}
          max={1}
          step={0.05}
          onChange={setAmbientIntensity}
          formatValue={(v) => `${Math.round(v * 100)}%`}
        />
        <div className="color-picker">
          <span className="slider-label">Background</span>
          <div className="color-options">
            {BG_COLORS.map((color) => (
              <button
                key={color.value}
                type="button"
                className={`color-btn ${sceneParams.backgroundColor === color.value ? 'active' : ''}`}
                style={{ backgroundColor: color.value }}
                onClick={() => setBackgroundColor(color.value)}
                title={color.name}
                aria-label={`Set background to ${color.name}`}
              />
            ))}
          </div>
        </div>
      </section>

      <section className="control-section">
        <h3>Points & Connections</h3>
        <SliderControl
          label="Point Size"
          value={visualizationParams.nodeSize}
          min={0.01}
          max={0.2}
          step={0.01}
          onChange={setNodeSize}
          formatValue={(v) => v.toFixed(2)}
        />
        <SliderControl
          label="Line Width"
          value={visualizationParams.linkThickness}
          min={1}
          max={10}
          step={0.5}
          onChange={setLinkThickness}
          formatValue={(v) => v.toFixed(1)}
        />
        <SliderControl
          label="Node Overlap Spread"
          value={visualizationParams.nodeOverlapSpread}
          min={0}
          max={0.5}
          step={0.01}
          onChange={setNodeOverlapSpread}
          formatValue={(v) => v.toFixed(2)}
        />
        <SliderControl
          label="Vocabulary Spread"
          value={visualizationParams.vocabSpread}
          min={0.5}
          max={5}
          step={0.1}
          onChange={setVocabSpread}
          formatValue={(v) => `${v.toFixed(1)}x`}
        />
        <ToggleControl
          label="Show top-k alternatives"
          checked={visualizationParams.showTopKAlternatives}
          onChange={setShowTopKAlternatives}
        />
        <ToggleControl
          label="Show top-k only on hover / select"
          checked={visualizationParams.showTopKOnInteractionOnly}
          onChange={setShowTopKOnInteractionOnly}
        />
      </section>

      <section className="control-section">
        <h3>Labels</h3>
        <SliderControl
          label="Opacity"
          value={visualizationParams.textOpacity}
          min={0}
          max={1}
          step={0.05}
          onChange={setTextOpacity}
          formatValue={(v) => `${Math.round(v * 100)}%`}
        />
        <SliderControl
          label="Visible Range"
          value={visualizationParams.labelFadeDistance}
          min={10}
          max={100}
          step={5}
          onChange={setLabelFadeDistance}
          formatValue={(v) => `${v.toFixed(0)}m`}
        />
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
      )}
    </div>
  )
}

export default memo(VisualizationControls)