import { useState } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import '../ControlPanel.css'

export function Step4_Clustering() {
  const pipeline = useStore((s) => s.pipeline)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const setClusterResult = useStore((s) => s.setClusterResult)
  const setClusterLoading = useStore((s) => s.setClusterLoading)
  const setClusterError = useStore((s) => s.setClusterError)

  const config = pipeline.steps[3].config
  const runClustering = config.runClustering ?? true
  const [minClusterSize, setMinClusterSize] = useState<number>((config.minClusterSize as number) ?? 30)
  const [minSamples, setMinSamples] = useState<number>((config.minSamples as number) ?? 5)
  const [computing, setComputing] = useState(false)

  const handleCompute = async () => {
    if (!runClustering) {
      setPipelineStepConfig(3, { runClustering: false })
      setPipelineStepStatus(3, 'complete')
      toast.success('Skipped clustering')
      return
    }

    setComputing(true)
    setClusterLoading(true)
    setClusterError(null)
    setPipelineStepStatus(3, 'active')

    try {
      const result = await api.clusterVocabulary(minClusterSize, minSamples)
      setClusterResult(result)
      setPipelineStepConfig(3, { runClustering: true, minClusterSize, minSamples })
      setPipelineStepStatus(3, 'complete')
      toast.success(
        `Found ${result.nClusters} clusters (${(result.noiseFraction * 100).toFixed(1)}% noise)`
      )
    } catch (error) {
      console.error('Clustering failed:', error)
      const detail = error instanceof Error ? error.message : ''
      setClusterError(detail || 'Clustering failed')
      setPipelineStepStatus(3, 'error')
      toast.error(detail || 'Clustering failed')
    } finally {
      setComputing(false)
      setClusterLoading(false)
    }
  }

  const isComplete = pipeline.steps[3].status === 'complete'
  const result = useStore((s) => s.clusterResult)

  return (
    <div>
      <h4>Step 4: Clustering</h4>

      <div className="pipeline-field">
        <label className="pipeline-toggle">
          <input
            type="checkbox"
            checked={runClustering}
            onChange={(e) => setPipelineStepConfig(3, { runClustering: e.target.checked })}
          />
          Run HDBSCAN clustering
        </label>
      </div>

      {runClustering && (
        <>
          <div className="pipeline-field pipeline-slider">
            <div className="pipeline-slider-header">
              <span className="pipeline-slider-label">min_cluster_size</span>
              <span className="pipeline-slider-value">{minClusterSize}</span>
            </div>
            <input
              type="range"
              min={2}
              max={200}
              step={1}
              value={minClusterSize}
              onChange={(e) => setMinClusterSize(parseInt(e.target.value, 10))}
              className="slider-input"
            />
            <div className="pipeline-slider-range">
              <span>2</span>
              <span>200</span>
            </div>
            <p className="pipeline-hint">Smallest retained cluster</p>
          </div>

          <div className="pipeline-field pipeline-slider">
            <div className="pipeline-slider-header">
              <span className="pipeline-slider-label">min_samples</span>
              <span className="pipeline-slider-value">{minSamples}</span>
            </div>
            <input
              type="range"
              min={1}
              max={50}
              step={1}
              value={minSamples}
              onChange={(e) => setMinSamples(parseInt(e.target.value, 10))}
              className="slider-input"
            />
            <div className="pipeline-slider-range">
              <span>1</span>
              <span>50</span>
            </div>
            <p className="pipeline-hint">Density threshold</p>
          </div>
        </>
      )}

      <div className="pipeline-actions">
        <button
          className="pipeline-btn primary"
          onClick={handleCompute}
          disabled={computing}
        >
          {computing ? 'Computing...' : isComplete ? 'Recompute Clusters' : 'Compute Clusters'}
        </button>
      </div>

      {isComplete && result && (
        <div className="pipeline-result">
          <div className="pipeline-result-row">
            <span>Clusters</span>
            <span>{result.nClusters}</span>
          </div>
          <div className="pipeline-result-row">
            <span>Noise</span>
            <span>{(result.noiseFraction * 100).toFixed(1)}%</span>
          </div>
          <div className="pipeline-result-row">
            <span>Total tokens</span>
            <span>{result.totalTokens.toLocaleString()}</span>
          </div>
        </div>
      )}
    </div>
  )
}
