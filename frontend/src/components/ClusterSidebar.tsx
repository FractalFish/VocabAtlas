import React, { useMemo, useState } from 'react'
import { useStore } from '../hooks/useStore'
import { useResizable } from '../hooks/useResizable'
import { clusterCSSColor, supersenseCSSColor } from '../utils/clusterColors'
import './ClusterSidebar.css'

function pct(v: number) { return (v * 100).toFixed(1) + '%' }
function fmt(v: number | null, decimals = 3) {
  return v === null ? '—' : v.toFixed(decimals)
}

export const ClusterSidebar: React.FC = () => {
  const clusterResult       = useStore(s => s.clusterResult)
  const validationResult    = useStore(s => s.validationResult)
  const vocabularyPositions = useStore(s => s.vocabularyPositions)
  const trajectory          = useStore(s => s.trajectory)
  const highlightedClusterId    = useStore(s => s.highlightedClusterId)
  const setHighlightedClusterId = useStore(s => s.setHighlightedClusterId)
  const setCameraFocusTarget    = useStore(s => s.setCameraFocusTarget)

  const [isOpen, setIsOpen] = useState(true)
  const [search, setSearch] = useState('')

  const { width, sidebarRef, handleMouseDown } = useResizable('ll-cluster-sidebar', 0.18, 'right')

  if (!clusterResult) return null

  const { clusters, tokenClusterIds, nClusters, noiseFraction, totalTokens } = clusterResult
  const metrics = validationResult?.metrics ?? null

  // annotation lookup: cluster id → supersense info
  const annotationMap = useMemo(() => {
    const m = new Map<number, { supersense: string | null; pct: number }>()
    validationResult?.clusterAnnotations.forEach(a => {
      m.set(a.clusterId, { supersense: a.dominantSupersense, pct: a.dominantSupersensePct })
    })
    return m
  }, [validationResult])

  // token id → cluster id (for trajectory step badges)
  const tokenIdToCluster = useMemo(() => {
    const m = new Map<number, number>()
    if (!vocabularyPositions) return m
    vocabularyPositions.tokens.forEach((tok, i) => {
      const cid = tokenClusterIds[i]
      if (cid !== -1) m.set(tok.id, cid)
    })
    return m
  }, [vocabularyPositions, tokenClusterIds])

  // trajectory visits: ordered unique cluster ids that the trajectory passes through
  const trajectoryVisits = useMemo(() => {
    const seen: number[] = []
    const set = new Set<number>()
    trajectory.steps.forEach(step => {
      const cid = tokenIdToCluster.get(step.token.id)
      if (cid !== undefined && !set.has(cid)) { set.add(cid); seen.push(cid) }
    })
    return seen
  }, [trajectory.steps, tokenIdToCluster])

  // selected cluster data for detail layer
  const selectedCluster = highlightedClusterId !== null
    ? clusters.find(c => c.id === highlightedClusterId) ?? null
    : null
  const selectedAnnotation = highlightedClusterId !== null
    ? annotationMap.get(highlightedClusterId) ?? null
    : null

  // indices of tokens in the highlighted cluster (for camera focus + count)
  const selectedTokenIndices = useMemo(() => {
    if (highlightedClusterId === null) return []
    return tokenClusterIds
      .map((cid, i) => (cid === highlightedClusterId ? i : -1))
      .filter(i => i !== -1)
  }, [highlightedClusterId, tokenClusterIds])

  const focusOnCluster = () => {
    if (!vocabularyPositions || selectedTokenIndices.length === 0) return
    let sx = 0, sy = 0, sz = 0
    selectedTokenIndices.forEach(i => {
      const [x, y, z] = vocabularyPositions.tokens[i].position
      sx += x; sy += y; sz += z
    })
    const n = selectedTokenIndices.length
    // compute centroid then offset camera so the full cluster is in view
    const cx = sx / n, cy = sy / n, cz = sz / n
    let maxR = 0
    selectedTokenIndices.forEach(i => {
      const [x, y, z] = vocabularyPositions.tokens[i].position
      const d = Math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
      if (d > maxR) maxR = d
    })
    const offset = Math.max(maxR * 1.5, 3)
    // place the camera target so CameraController's +2 ends up at centroid + offset
    setCameraFocusTarget([cx + offset * 0.55, cy + offset * 0.55, cz + offset * 0.55])
  }

  const filteredClusters = clusters.filter(c => {
    if (!search) return true
    const term = search.toLowerCase()
    if (annotationMap.get(c.id)?.supersense?.toLowerCase().includes(term)) return true
    return c.topTokens.some(t => t.toLowerCase().includes(term))
  })
  const maxSize = clusters.reduce((m, c) => Math.max(m, c.size), 0)

  const isLayerDetail = highlightedClusterId !== null

  return (
    <aside
      ref={(el) => { sidebarRef.current = el }}
      className={`cluster-sidebar sidebar-right ${isOpen ? '' : 'collapsed'}`}
      style={isOpen ? { width, minWidth: width, transition: 'none' } : undefined}
    >
      {isOpen && <div className="resize-handle resize-handle--left" onMouseDown={handleMouseDown} />}

      <div className="sidebar-right-toggle">
        <button className="sidebar-right-toggle-btn" onClick={() => setIsOpen(!isOpen)}>
          {isOpen ? '▸ Collapse' : '◂'}
        </button>
      </div>

      <div className="cluster-sidebar-content" style={{ display: isOpen ? 'flex' : 'none' }}>

        {/* ── Shared header ─────────────────────────────── */}
        <div className="cluster-sidebar-header">
          <div className="cluster-sidebar-title-row">
            {isLayerDetail && (
              <button className="cluster-back-btn" onClick={() => setHighlightedClusterId(null)}>
                ← Back
              </button>
            )}
            <h2>{isLayerDetail ? `Cluster ${highlightedClusterId}` : 'Clusters'}</h2>
            {!isLayerDetail && (
              <span className="cluster-count-badge">{nClusters}</span>
            )}
          </div>

          {/* Metrics strip — always shown if available */}
          {metrics && (
            <div className="cluster-metrics-strip">
              <span title="Normalised Mutual Information vs WordNet">NMI {fmt(metrics.nmi, 2)}</span>
              <span title="Adjusted Rand Index vs WordNet">ARI {fmt(metrics.ari, 2)}</span>
              {metrics.silhouette !== null && (
                <span title="Silhouette score on 3D positions">Sil {fmt(metrics.silhouette, 2)}</span>
              )}
            </div>
          )}

          {/* Noise row */}
          {!isLayerDetail && (
            <div className="cluster-noise-row">
              <span>Noise</span>
              <div className="cluster-noise-bar">
                <div style={{ width: pct(noiseFraction), background: '#555' }} />
              </div>
              <span>{pct(noiseFraction)}</span>
            </div>
          )}
        </div>

        {/* ── Layer 1: Cluster list ─────────────────────── */}
        {!isLayerDetail && (
          <div className="cluster-list-layer">
            {/* Trajectory visit strip */}
            {trajectoryVisits.length > 0 && (
              <div className="cluster-trajectory-visits">
                <span className="cluster-visits-label">Trajectory visits:</span>
                {trajectoryVisits.map((cid, i) => {
                  const ann = annotationMap.get(cid)
                  return (
                    <button
                      key={i}
                      className="cluster-visit-chip"
                      style={{ borderColor: clusterCSSColor(cid) }}
                      onClick={() => setHighlightedClusterId(cid)}
                      title={ann?.supersense ?? `Cluster ${cid}`}
                    >
                      {ann?.supersense?.split('.')[1] ?? cid}
                    </button>
                  )
                })}
              </div>
            )}

            <input
              className="cluster-search-input"
              placeholder="Filter by token or supersense…"
              value={search}
              onChange={e => setSearch(e.target.value)}
            />

            <div className="cluster-list">
              {filteredClusters.map(cluster => {
                const ann = annotationMap.get(cluster.id)
                const isHighlighted = highlightedClusterId === cluster.id
                return (
                  <div
                    key={cluster.id}
                    className={`cluster-list-item ${isHighlighted ? 'highlighted' : ''}`}
                    onClick={() => setHighlightedClusterId(isHighlighted ? null : cluster.id)}
                  >
                    <div className="cluster-list-item-header">
                      <div
                        className="cluster-color-dot"
                        style={{ background: clusterCSSColor(cluster.id) }}
                      />
                      {ann?.supersense ? (
                        <span
                          className="cluster-supersense-badge"
                          style={{ color: supersenseCSSColor(ann.supersense) }}
                        >
                          {ann.supersense}
                          <span className="cluster-supersense-pct">{pct(ann.pct)}</span>
                        </span>
                      ) : (
                        <span className="cluster-no-supersense">Cluster {cluster.id}</span>
                      )}
                      <span className="cluster-size-label">{cluster.size.toLocaleString()}</span>
                    </div>
                    <div className="cluster-size-bar-row">
                      <div
                        className="cluster-size-bar-fill"
                        style={{
                          width: pct(cluster.size / maxSize),
                          background: clusterCSSColor(cluster.id),
                        }}
                      />
                    </div>
                    <div className="cluster-top-tokens">
                      {cluster.topTokens.slice(0, 6).join('  ·  ')}
                    </div>
                  </div>
                )
              })}
              {filteredClusters.length === 0 && (
                <div className="cluster-empty">No clusters match.</div>
              )}
            </div>
          </div>
        )}

        {/* ── Layer 2: Cluster detail ───────────────────── */}
        {isLayerDetail && selectedCluster && (
          <div className="cluster-detail-layer">
            {/* Identity */}
            <div className="cluster-detail-identity">
              <div
                className="cluster-color-swatch"
                style={{ background: clusterCSSColor(selectedCluster.id) }}
              />
              <div className="cluster-detail-meta">
                {selectedAnnotation?.supersense ? (
                  <div
                    className="cluster-detail-supersense"
                    style={{ color: supersenseCSSColor(selectedAnnotation.supersense) }}
                  >
                    {selectedAnnotation.supersense}
                    <span className="cluster-detail-supersense-pct">
                      {' '}{pct(selectedAnnotation.pct)}
                    </span>
                  </div>
                ) : (
                  <div className="cluster-detail-supersense">—</div>
                )}
                <div className="cluster-detail-stats">
                  {selectedCluster.size.toLocaleString()} tokens
                  {' '}({pct(selectedCluster.size / totalTokens)} of vocab)
                </div>
              </div>
            </div>

            {/* Camera focus */}
            <button className="cluster-focus-btn" onClick={focusOnCluster}>
              Focus in 3D
            </button>

            {/* Trajectory steps in this cluster */}
            {trajectoryVisits.includes(selectedCluster.id) && (
              <div className="cluster-detail-trajectory">
                <div className="cluster-detail-section-label">Trajectory steps in this cluster</div>
                <div className="cluster-detail-steps">
                  {trajectory.steps
                    .filter(s => tokenIdToCluster.get(s.token.id) === selectedCluster.id)
                    .map(s => (
                      <span key={s.step} className="cluster-step-chip">
                        {s.token.text.replace(/ /g, '▁')}
                      </span>
                    ))
                  }
                </div>
              </div>
            )}

            {/* Top tokens */}
            <div className="cluster-detail-tokens">
              <div className="cluster-detail-section-label">
                Representative tokens
                {selectedTokenIndices.length > selectedCluster.topTokens.length && (
                  <span className="cluster-detail-token-count">
                    {' '}(top {selectedCluster.topTokens.length} of {selectedTokenIndices.length.toLocaleString()})
                  </span>
                )}
              </div>
              <div className="cluster-token-grid">
                {selectedCluster.topTokens.map((tok, i) => (
                  <span key={i} className="cluster-token-chip">{tok}</span>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  )
}
