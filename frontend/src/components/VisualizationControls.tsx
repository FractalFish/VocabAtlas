import { useEffect, useCallback, useState } from 'react'
import { useStore, DEFAULT_VIS_PARAMS, DEFAULT_SCENE_PARAMS } from '../hooks/useStore'
import { useResizable } from '../hooks/useResizable'
import { Slider } from './Slider'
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
    setVocabSpread,
    setAutoRotate,
    setShowTopKAlternatives,
    setShowTopKOnInteractionOnly,
    setPointOpacity,
    setConnectionOpacity,
    setAutoRotateSpeed,
    setShowAxes,
    setShowGrid,
    setBackgroundColor,
    setAmbientIntensity,
    setFov,
    setSceneParams,
    vocabularyPositions,
    setCameraFocusBounds,
  } = useStore()

  const { width: panelWidth, sidebarRef: panelRef, handleMouseDown: handleResizeDown } = useResizable('ll-viz-controls', 0.15, 'left', 200, 500)

  const handleRefocusVocabulary = useCallback(() => {
    if (!vocabularyPositions || vocabularyPositions.tokens.length === 0) return
    const spread = visualizationParams.vocabSpread
    const tokens = vocabularyPositions.tokens
    const rawCentroid = tokens.reduce(
      (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
      { x: 0, y: 0, z: 0 }
    )
    rawCentroid.x /= tokens.length
    rawCentroid.y /= tokens.length
    rawCentroid.z /= tokens.length

    // Scale points relative to centroid, then compute new centroid and radius
    const scaledPoints = tokens.map(t => [
      rawCentroid.x + (t.position[0] - rawCentroid.x) * spread,
      rawCentroid.y + (t.position[1] - rawCentroid.y) * spread,
      rawCentroid.z + (t.position[2] - rawCentroid.z) * spread,
    ] as [number, number, number])

    const centroid: [number, number, number] = [0, 0, 0]
    scaledPoints.forEach(p => {
      centroid[0] += p[0]
      centroid[1] += p[1]
      centroid[2] += p[2]
    })
    centroid[0] /= scaledPoints.length
    centroid[1] /= scaledPoints.length
    centroid[2] /= scaledPoints.length

    let maxDist = 0
    scaledPoints.forEach(p => {
      const dist = Math.sqrt(
        (p[0] - centroid[0]) ** 2 +
        (p[1] - centroid[1]) ** 2 +
        (p[2] - centroid[2]) ** 2
      )
      maxDist = Math.max(maxDist, dist)
    })

    setCameraFocusBounds({ centroid, radius: Math.max(maxDist, 2) })
  }, [vocabularyPositions, visualizationParams.vocabSpread, setCameraFocusBounds])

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
    <div className="visualization-controls-overlay" ref={(el) => { panelRef.current = el }} style={{ width: panelWidth }}>
      <div className="visualization-controls-bar">
        <button
          className="visualization-controls-toggle"
          onClick={() => setPanelOpen(o => !o)}
          title="Toggle visualization controls"
        >
          <span>View Controls</span>
          <span>{panelOpen ? '▾' : '▸'}</span>
        </button>
        <button
          className="refocus-btn"
          onClick={handleRefocusVocabulary}
          title="Re-centre camera on vocabulary"
        >
          Re-focus
        </button>
      </div>
      {!panelOpen ? null : (
        <>
          <div className="resize-handle resize-handle--right" onMouseDown={handleResizeDown} />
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
                <Slider
                  label="Rotation Speed"
                  value={sceneParams.autoRotateSpeed}
                  min={0.1}
                  max={5}
                  step={0.1}
                  onChange={setAutoRotateSpeed}
                  formatValue={(v) => `${v.toFixed(1)}x`}
                />
              )}
              <Slider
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
              <Slider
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
              <Slider
                label="Point Size"
                value={visualizationParams.nodeSize}
                min={0.01}
                max={0.2}
                step={0.01}
                onChange={setNodeSize}
                formatValue={(v) => v.toFixed(2)}
              />
              <Slider
                label="Line Width"
                value={visualizationParams.linkThickness}
                min={1}
                max={10}
                step={0.5}
                onChange={setLinkThickness}
                formatValue={(v) => v.toFixed(1)}
              />
              <Slider
                label="Vocabulary Spread"
                value={visualizationParams.vocabSpread}
                min={0.5}
                max={5}
                step={0.1}
                onChange={setVocabSpread}
                formatValue={(v) => `${v.toFixed(1)}x`}
              />
              <Slider
                label="Point Opacity"
                value={visualizationParams.pointOpacity}
                min={0}
                max={1}
                step={0.05}
                onChange={setPointOpacity}
                formatValue={(v) => `${Math.round(v * 100)}%`}
              />
              <Slider
                label="Connection Opacity"
                value={visualizationParams.connectionOpacity}
                min={0}
                max={1}
                step={0.05}
                onChange={setConnectionOpacity}
                formatValue={(v) => `${Math.round(v * 100)}%`}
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
              <Slider
                label="Opacity"
                value={visualizationParams.textOpacity}
                min={0}
                max={1}
                step={0.05}
                onChange={setTextOpacity}
                formatValue={(v) => `${Math.round(v * 100)}%`}
              />
              <Slider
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
        </>
      )}
    </div>
  )
}

export default VisualizationControls