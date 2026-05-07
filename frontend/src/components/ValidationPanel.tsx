import { useState } from 'react'
import { useStore } from '../hooks/useStore'
import { api } from '../services/api'
import type { ClusterInfo } from '../types'
import './ValidationPanel.css'

export function ValidationPanel() {
  const validationResult   = useStore(s => s.validationResult)
  const validationLoading  = useStore(s => s.validationLoading)
  const validationError    = useStore(s => s.validationError)
  const vocabularyPositions = useStore(s => s.vocabularyPositions)
  const highlightedClusterId = useStore(s => s.highlightedClusterId)
  const setValidationResult  = useStore(s => s.setValidationResult)
  const setValidationLoading = useStore(s => s.setValidationLoading)
  const setValidationError   = useStore(s => s.setValidationError)
  const setHighlightedClusterId = useStore(s => s.setHighlightedClusterId)

  const [minClusterSize, setMinClusterSize] = useState(30)
  const [search, setSearch] = useState('')

  const canValidate = !!vocabularyPositions && !validationLoading

  const handleValidate = async () => {
    setValidationLoading(true)
    setValidationError(null)
    try {
      const result = await api.validateVocabulary(minClusterSize)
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

  const filteredClusters = (validationResult?.clusters ?? []).filter(c => {
    if (!search) return true
    const q = search.toLowerCase()
    return (
      c.topTokens.some(t => t.toLowerCase().includes(q)) ||
      (c.dominantSupersense ?? '').toLowerCase().includes(q)
    )
  })

  return (
    <div className="validation-panel">
      <div className="validation-header">
        <span className="validation-title">Cluster Validation</span>
        {validationResult?.embeddingSpace && (
          <span className="validation-space-badge">{validationResult.embeddingSpace}</span>
        )}
      </div>

      {/* Controls */}
      <div className="validation-controls">
        <div className="validation-param">
          <label htmlFor="min-cluster-size">Min cluster size</label>
          <input
            id="min-cluster-size"
            type="number"
            min={5}
            max={200}
            value={minClusterSize}
            onChange={e => setMinClusterSize(parseInt(e.target.value, 10) || 30)}
            className="param-input"
          />
        </div>
        <button
          className={`validate-btn ${validationLoading ? 'loading' : ''}`}
          onClick={handleValidate}
          disabled={!canValidate}
          title={!vocabularyPositions ? 'Load vocabulary first' : ''}
        >
          {validationLoading ? 'Running…' : 'Run Validation'}
        </button>
      </div>

      {validationError && (
        <div className="validation-error">{validationError}</div>
      )}

      {validationResult && (
        <>
          {/* Metrics summary */}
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

          <div className="validation-coverage">
            {validationResult.metrics.wnLabelledTokens.toLocaleString()} /{' '}
            {validationResult.totalTokens.toLocaleString()} tokens have WordNet labels
            &nbsp;({pct(validationResult.metrics.wnLabelledTokens / validationResult.totalTokens)})
          </div>

          {/* Cluster browser */}
          <div className="cluster-browser-header">
            <span>Clusters ({validationResult.clusters.length})</span>
            <input
              className="cluster-search"
              placeholder="filter by token or supersense…"
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>

          <div className="cluster-list">
            {filteredClusters.map((cluster: ClusterInfo) => (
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
                  {cluster.dominantSupersense && (
                    <span className="cluster-supersense">
                      {cluster.dominantSupersense}
                      <span className="supersense-pct">
                        {' '}{pct(cluster.dominantSupersensePct)}
                      </span>
                    </span>
                  )}
                </div>
                <div className="cluster-tokens">
                  {cluster.topTokens.slice(0, 10).join('  ·  ')}
                </div>
              </div>
            ))}
            {filteredClusters.length === 0 && search && (
              <div className="cluster-empty">No clusters match "{search}"</div>
            )}
          </div>
        </>
      )}

      {!validationResult && !validationLoading && !validationError && (
        <div className="validation-hint">
          {vocabularyPositions
            ? 'Run validation to see NMI/ARI scores and inspect cluster membership.'
            : 'Load a vocabulary model first, then run validation.'}
        </div>
      )}
    </div>
  )
}
