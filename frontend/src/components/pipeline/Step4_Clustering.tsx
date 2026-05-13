import { useState } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { api } from '../../services/api'
import { Slider } from '../Slider'
import {
  CLUSTER_MIN_CLUSTER_SIZE_RANGE,
  CLUSTER_MIN_SAMPLES_RANGE,
  DEFAULT_RUN_CLUSTERING,
} from '../../constants/pipeline'
import '../ControlPanel.css'

export function Step4_Clustering() {
  const setClusterResult = useStore((s) => s.setClusterResult)
  const setClusterLoading = useStore((s) => s.setClusterLoading)
  const setClusterError = useStore((s) => s.setClusterError)
  const clusterResult = useStore((s) => s.clusterResult)

  const { config, status, updateConfig, activate, complete, fail } = usePipelineStep(3)

  const runClustering = config.runClustering ?? DEFAULT_RUN_CLUSTERING
  const [minClusterSize, setMinClusterSize] = useState<number>((config.minClusterSize as number) ?? CLUSTER_MIN_CLUSTER_SIZE_RANGE.default)
  const [minSamples, setMinSamples] = useState<number>((config.minSamples as number) ?? CLUSTER_MIN_SAMPLES_RANGE.default)
  const [computing, setComputing] = useState(false)

  const handleCompute = async () => {
    if (!runClustering) {
      updateConfig({ runClustering: false })
      complete()
      toast.success('Skipped clustering')
      return
    }

    setComputing(true)
    setClusterLoading(true)
    setClusterError(null)
    activate()

    try {
      const result = await api.clusterVocabulary(minClusterSize, minSamples)
      setClusterResult(result)
      updateConfig({ runClustering: true, minClusterSize, minSamples })
      complete()
      toast.success(
        `Found ${result.nClusters} clusters (${(result.noiseFraction * 100).toFixed(1)}% noise)`
      )
    } catch (error) {
      console.error('Clustering failed:', error)
      const detail = error instanceof Error ? error.message : ''
      setClusterError(detail || 'Clustering failed')
      fail()
      toast.error(detail || 'Clustering failed')
    } finally {
      setComputing(false)
      setClusterLoading(false)
    }
  }

  const isComplete = status === 'complete'

  return (
    <div>
      <h4>Step 4: Clustering</h4>

      <div className="pipeline-field">
        <label className="pipeline-toggle">
          <input
            type="checkbox"
            checked={runClustering}
            onChange={(e) => updateConfig({ runClustering: e.target.checked })}
          />
          Run HDBSCAN clustering
        </label>
      </div>

      {runClustering && (
        <>
          <Slider
            label="min_cluster_size"
            min={CLUSTER_MIN_CLUSTER_SIZE_RANGE.min}
            max={CLUSTER_MIN_CLUSTER_SIZE_RANGE.max}
            step={CLUSTER_MIN_CLUSTER_SIZE_RANGE.step}
            value={minClusterSize}
            onChange={setMinClusterSize}
            hint="Smallest retained cluster"
          />
          <Slider
            label="min_samples"
            min={CLUSTER_MIN_SAMPLES_RANGE.min}
            max={CLUSTER_MIN_SAMPLES_RANGE.max}
            step={CLUSTER_MIN_SAMPLES_RANGE.step}
            value={minSamples}
            onChange={setMinSamples}
            hint="Density threshold"
          />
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

      {isComplete && clusterResult && (
        <div className="pipeline-result">
          <div className="pipeline-result-row">
            <span>Clusters</span>
            <span>{clusterResult.nClusters}</span>
          </div>
          <div className="pipeline-result-row">
            <span>Noise</span>
            <span>{(clusterResult.noiseFraction * 100).toFixed(1)}%</span>
          </div>
          <div className="pipeline-result-row">
            <span>Total tokens</span>
            <span>{clusterResult.totalTokens.toLocaleString()}</span>
          </div>
        </div>
      )}
    </div>
  )
}
