import { useState } from 'react'
import { useStore } from '../hooks/useStore'
import { api } from '../services/api'
import type { VocabularyCluster, ClusterAnnotation } from '../types'
import './ValidationPanel.css'

export function ValidationPanel() {
  const vocabularyPositions    = useStore(s => s.vocabularyPositions)
  const clusterResult          = useStore(s => s.clusterResult)
  const clusterLoading         = useStore(s => s.clusterLoading)
  const clusterError           = useStore(s => s.clusterError)
  const validationResult       = useStore(s => s.validationResult)
  const validationLoading      = useStore(s => s.validationLoading)
  const validationError        = useStore(s => s.validationError)
  const highlightedClusterId   = useStore(s => s.highlightedClusterId)
  const setClusterResult       = useStore(s => s.setClusterResult)
  const setClusterLoading      = useStore(s => s.setClusterLoading)
  const setClusterError        = useStore(s => s.setClusterError)
  const setValidationResult    = useStore(s => s.setValidationResult)
  const setValidationLoading   = useStore(s => s.setValidationLoading)
  const setValidationError     = useStore(s => s.setValidationError)
  const setHighlightedClusterId = useStore(s => s.setHighlightedClusterId)

  const [minClusterSize, setMinClusterSize] = useState(30)
  const [minSamples, setMinSamples] = useState(5)
  const [search, setSearch] = useState('')

  const canCluster   = !!vocabularyPositions && !clusterLoading && !validationLoading
  const canValidate  = !!clusterResult && !clusterLoading && !validationLoading

  const handleCluster = async () => {
    setClusterLoading(true)
    setClusterError(null)
    try {
      const result = await api.clusterVocabulary(minClusterSize, minSamples)
      setClusterResult(result)   // also clears validationResult + highlightedClusterId
    } catch (err: unknown) {
      setClusterError(err instanceof Error ? err.message : 'Clustering failed')
    } finally {
      setClusterLoading(false)
    }
  }

  const handleValidate = async () => {
    setValidationLoading(true)
    setValidationError(null)
    try {
      const result = await api.validateVocabulary()
      setValidationResult(result)
    } catch (err: unknown) {
      setValidationError(err instanceof Error ? err.message : 'Validation failed')
    } finally {
      setValidationLoading(false)
    }
  }

  const fmt = (v: number | null, digits = 4) =>
    v === null ? '—' : v.toFixed(digits)

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`

  const metricColor = (v: number | null, thresholds: [number, number]) => {
    if (v === null) return ''
    if (v >= thresholds[1]) return 'metric-good'
    if (v >= thresholds[0]) return 'metric-mid'
    return 'metric-poor'
  }

  // Build annotation lookup keyed by cluster id
  const annotationMap = new Map<number, ClusterAnnotation>(
    (validationResult?.clusterAnnotations ?? []).map(a => [a.clusterId, a])
  )

  const filteredClusters = (clusterResult?.clusters ?? []).filter(c => {
    if (!search) return true
    const q = search.toLowerCase()
    const ann = annotationMap.get(c.id)
    return (
      c.topTokens.some(t => t.toLowerCase().includes(q)) ||
      (ann?.dominantSupersense ?? '').toLowerCase().includes(q)
    )
  })

  return (
    <div className="validation-panel">
      <div className="validation-header">
        <span className="validation-title">Cluster Validation</span>
        {clusterResult?.embeddingSpace && (
          <span className="validation-space-badge">{clusterResult.embeddingSpace}</span>
        )}
      </div>

      {/* ── Section 1: Compute Clusters ── */}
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

      {/* ── Section 2: WordNet Validation ── */}
      <div className="validation-section-header">
        <span className="validation-section-label">WordNet Validation</span>
        <button
          className={`validate-btn validate-btn--small ${validationLoading ? 'loading' : ''}`}
          onClick={handleValidate}
          disabled={!canValidate}
          title={!clusterResult ? 'Compute clusters first' : ''}
        >
          {validationLoading ? 'Running…' : 'Run Validation'}
        </button>
      </div>

      {validationError && (
        <div className="validation-error">{validationError}</div>
      )}

      {validationResult && (
        <div className="metrics-grid">
          <div className={`metric-card ${metricColor(validationResult.metrics.nmi, [0.15, 0.3])}`}>
            <span className="metric-label">NMI</span>
            <span className="metric-value">{fmt(validationResult.metrics.nmi)}</span>
            <span className="metric-sub">vs WordNet</span>
          </div>
          <div className={`metric-card ${metricColor(validationResult.metrics.ari, [0.05, 0.15])}`}>
            <span className="metric-label">ARI</span>
            <span className="metric-value">{fmt(validationResult.metrics.ari)}</span>
            <span className="metric-sub">vs WordNet</span>
          </div>
          <div className={`metric-card ${metricColor(validationResult.metrics.silhouette, [0.2, 0.35])}`}>
            <span className="metric-label">Silhouette</span>
            <span className="metric-value">{fmt(validationResult.metrics.silhouette)}</span>
            <span className="metric-sub">internal</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Clusters</span>
            <span className="metric-value">{validationResult.metrics.nClusters}</span>
            <span className="metric-sub">noise {pct(validationResult.metrics.noiseFraction)}</span>
          </div>
        </div>
      )}

      {validationResult && (
        <div className="validation-coverage">
          {validationResult.metrics.wnLabelledTokens.toLocaleString()} /{' '}
          {clusterResult!.totalTokens.toLocaleString()} tokens have WordNet labels
          &nbsp;({pct(validationResult.metrics.wnLabelledTokens / clusterResult!.totalTokens)})
        </div>
      )}

      {/* ── Cluster browser ── */}
      {clusterResult && (
        <>
          <div className="cluster-browser-header">
            <span>Clusters ({clusterResult.clusters.length})</span>
            <input
              className="cluster-search"
              placeholder="filter by token or supersense…"
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>

          <div className="cluster-list">
            {filteredClusters.map((cluster: VocabularyCluster) => {
              const ann = annotationMap.get(cluster.id)
              return (
                <div
                  key={cluster.id}
                  className={`cluster-item ${highlightedClusterId === cluster.id ? 'highlighted' : ''}`}
                  onClick={() =>
                    setHighlightedClusterId(
                      highlightedClusterId === cluster.id ? null : cluster.id
                    )
                  }
                >
                  <div className="cluster-row-top">
                    <span className="cluster-size">{cluster.size} tokens</span>
                    {ann?.dominantSupersense && (
                      <span className="cluster-supersense">
                        {ann.dominantSupersense}
                        <span className="supersense-pct">
                          {' '}{pct(ann.dominantSupersensePct)}
                        </span>
                      </span>
                    )}
                  </div>
                  <div className="cluster-tokens">
                    {cluster.topTokens.slice(0, 10).join('  ·  ')}
                  </div>
                </div>
              )
            })}
            {filteredClusters.length === 0 && search && (
              <div className="cluster-empty">No clusters match "{search}"</div>
            )}
          </div>
        </>
      )}

      {!clusterResult && !clusterLoading && !clusterError && (
        <div className="validation-hint">
          {vocabularyPositions
            ? 'Compute clusters to inspect group membership, then run validation for NMI/ARI scores.'
            : 'Load a vocabulary model first, then compute clusters.'}
        </div>
      )}
    </div>
  )
}
