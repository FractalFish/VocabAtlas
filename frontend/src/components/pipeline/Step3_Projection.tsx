import { useState } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import '../ControlPanel.css'

const PROJECTION_METHODS = [
  { value: 'umap', label: 'UMAP' },
  { value: 'pca', label: 'PCA' },
]

export function Step3_Projection() {
  const modelProvider = useStore((s) => s.modelProvider)
  const modelName = useStore((s) => s.modelName)
  const pipeline = useStore((s) => s.pipeline)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const setVocabularyPositions = useStore((s) => s.setVocabularyPositions)
  const setVocabularyLoading = useStore((s) => s.setVocabularyLoading)
  const setVocabularyError = useStore((s) => s.setVocabularyError)

  const config = pipeline.steps[2].config
  const projectionMethod = config.projectionMethod ?? 'umap'
  const projectionParams = config.projectionParams ?? {}

  const [nNeighbors, setNNeighbors] = useState<number>((projectionParams.n_neighbors as number) ?? 15)
  const [minDist, setMinDist] = useState<number>((projectionParams.min_dist as number) ?? 0.1)
  const [computing, setComputing] = useState(false)

  const handleCompute = async () => {
    if (!modelName) {
      toast.error('Please complete Step 1 (Model Load) first')
      return
    }

    const params: Record<string, unknown> = {}
    if (projectionMethod === 'umap') {
      params.n_neighbors = nNeighbors
      params.min_dist = minDist
    }

    setComputing(true)
    setVocabularyLoading(true)
    setVocabularyError(null)
    setPipelineStepStatus(2, 'active')

    try {
      const positions = await api.getVocabularyPositions(
        modelProvider,
        modelName,
        projectionMethod,
        Object.keys(params).length > 0 ? params : undefined
      )
      setVocabularyPositions(positions)
      setPipelineStepConfig(2, { projectionMethod, projectionParams: params })
      setPipelineStepStatus(2, 'complete')
      invalidatePipelineSteps(3)
      toast.success(
        `Projected ${positions.vocabSize.toLocaleString()} tokens via ${positions.projectionMethod ?? projectionMethod}${positions.isCached ? ' (cached)' : ''}`
      )
    } catch (error) {
      console.error('Projection failed:', error)
      const detail = error instanceof Error ? error.message : ''
      setVocabularyError(detail || 'Projection failed')
      setPipelineStepStatus(2, 'error')
      toast.error(detail || 'Projection failed')
    } finally {
      setComputing(false)
      setVocabularyLoading(false)
    }
  }

  return (
    <div>
      <h4>Step 3: Projection</h4>

      <div className="pipeline-field">
        <label className="section-sublabel">Method</label>
        <select
          value={projectionMethod}
          onChange={(e) => setPipelineStepConfig(2, { projectionMethod: e.target.value })}
        >
          {PROJECTION_METHODS.map((m) => (
            <option key={m.value} value={m.value}>{m.label}</option>
          ))}
        </select>
      </div>

      {projectionMethod === 'umap' && (
        <>
          <div className="pipeline-field pipeline-slider">
            <div className="pipeline-slider-header">
              <span className="pipeline-slider-label">n_neighbors</span>
              <span className="pipeline-slider-value">{nNeighbors}</span>
            </div>
            <input
              type="range"
              min={2}
              max={100}
              step={1}
              value={nNeighbors}
              onChange={(e) => setNNeighbors(parseInt(e.target.value, 10))}
              className="slider-input"
            />
            <div className="pipeline-slider-range">
              <span>2</span>
              <span>100</span>
            </div>
            <p className="pipeline-hint">Local vs global structure trade-off</p>
          </div>

          <div className="pipeline-field pipeline-slider">
            <div className="pipeline-slider-header">
              <span className="pipeline-slider-label">min_dist</span>
              <span className="pipeline-slider-value">{minDist.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.0}
              max={1.0}
              step={0.01}
              value={minDist}
              onChange={(e) => setMinDist(parseFloat(e.target.value))}
              className="slider-input"
            />
            <div className="pipeline-slider-range">
              <span>0.00</span>
              <span>1.00</span>
            </div>
            <p className="pipeline-hint">Cluster compactness</p>
          </div>
        </>
      )}

      {projectionMethod === 'pca' && (
        <div className="pipeline-field">
          <label className="section-sublabel">n_components</label>
          <input type="text" value="3 (locked)" disabled />
          <p className="pipeline-hint">PCA always projects to 3D for visualization.</p>
        </div>
      )}

      <div className="pipeline-actions">
        <button
          className="pipeline-btn primary"
          onClick={handleCompute}
          disabled={computing || !modelName}
        >
          {computing ? 'Computing...' : 'Compute Projection'}
        </button>
      </div>
    </div>
  )
}
