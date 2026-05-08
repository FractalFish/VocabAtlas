import { useState } from 'react'
import { useStore } from '../hooks/useStore'
import { api } from '../services/api'
import './ValidationPanel.css'

export function ValidationPanel() {
  const vocabularyPositions = useStore(s => s.vocabularyPositions)
  const clusterLoading      = useStore(s => s.clusterLoading)
  const clusterError        = useStore(s => s.clusterError)
  const setClusterResult    = useStore(s => s.setClusterResult)
  const setClusterLoading   = useStore(s => s.setClusterLoading)
  const setClusterError     = useStore(s => s.setClusterError)

  const [minClusterSize, setMinClusterSize] = useState(30)
  const [minSamples, setMinSamples]         = useState(5)

  const canCluster = !!vocabularyPositions && !clusterLoading

  const handleCluster = async () => {
    setClusterLoading(true)
    setClusterError(null)
    try {
      const result = await api.clusterVocabulary(minClusterSize, minSamples)
      setClusterResult(result)
    } catch (err: unknown) {
      setClusterError(err instanceof Error ? err.message : 'Clustering failed')
    } finally {
      setClusterLoading(false)
    }
  }

  return (
    <div className="validation-panel">
      <div className="validation-header">
        <span className="validation-title">Cluster Settings</span>
      </div>

      <div className="validation-controls">
        <div className="validation-param">
          <label htmlFor="min-cluster-size">min_cluster_size</label>
          <input
            id="min-cluster-size"
            type="number"
            min={5}
            max={500}
            value={minClusterSize}
            onChange={e => setMinClusterSize(parseInt(e.target.value, 10) || 30)}
            className="param-input"
            title="Smallest retained cluster; larger values merge small clusters into noise"
          />
        </div>
        <div className="validation-param">
          <label htmlFor="min-samples">min_samples</label>
          <input
            id="min-samples"
            type="number"
            min={1}
            max={100}
            value={minSamples}
            onChange={e => setMinSamples(parseInt(e.target.value, 10) || 5)}
            className="param-input"
            title="Density threshold; higher values label more points as noise"
          />
        </div>
        <button
          className={`validate-btn ${clusterLoading ? 'loading' : ''}`}
          onClick={handleCluster}
          disabled={!canCluster}
          title={!vocabularyPositions ? 'Load vocabulary first' : ''}
        >
          {clusterLoading ? 'Clustering…' : 'Compute Clusters'}
        </button>
      </div>

      {clusterError && (
        <div className="validation-error">{clusterError}</div>
      )}

      {!clusterLoading && !clusterError && !vocabularyPositions && (
        <div className="validation-hint">
          Load a vocabulary model first, then compute clusters.
        </div>
      )}
    </div>
  )
}
