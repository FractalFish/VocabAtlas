import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useStore } from '../hooks/useStore'
import { useResizable } from '../hooks/useResizable'
import { clusterCSSColor, supersenseCSSColor } from '../utils/clusterColors'
import { api } from '../services/api'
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
  const validationLoading      = useStore(s => s.validationLoading)
  const validationError        = useStore(s => s.validationError)
  const setValidationResult    = useStore(s => s.setValidationResult)
  const setValidationLoading   = useStore(s => s.setValidationLoading)
  const setValidationError     = useStore(s => s.setValidationError)
  const hoveredVocabTokenId     = useStore(s => s.hoveredVocabTokenId)
  const setHoveredVocabTokenId  = useStore(s => s.setHoveredVocabTokenId)

  const [isOpen, setIsOpen] = useState(true)
  const [search, setSearch] = useState('')
  const [expandedClusterIds, setExpandedClusterIds] = useState<Set<number>>(new Set())

  const listRef  = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<number, HTMLDivElement | null>>({})

  const { width, sidebarRef, handleMouseDown } = useResizable('ll-cluster-sidebar', 0.18, 'right')

  if (!clusterResult) return null

  const { clusters, tokenClusterIds, nClusters, noiseFraction, totalTokens } = clusterResult
  const metrics = validationResult?.metrics ?? null

  const annotationMap = useMemo(() => {
    const m = new Map<number, { supersense: string | null; pct: number }>()
    validationResult?.clusterAnnotations.forEach(a => {
      m.set(a.clusterId, { supersense: a.dominantSupersense, pct: a.dominantSupersensePct })
    })
    return m
  }, [validationResult])

  const tokenIdToCluster = useMemo(() => {
    const m = new Map<number, number>()
    if (!vocabularyPositions) return m
    vocabularyPositions.tokens.forEach((tok, i) => {
      const cid = tokenClusterIds[i]
      if (cid !== -1) m.set(tok.id, cid)
    })
    return m
  }, [vocabularyPositions, tokenClusterIds])

  // text → first matching vocab entry (for hover/click on token chips)
  const tokenTextToVocab = useMemo(() => {
    const m = new Map<string, { id: number; position: [number, number, number] }>()
    vocabularyPositions?.tokens.forEach(tok => {
      if (!m.has(tok.text)) m.set(tok.text, { id: tok.id, position: tok.position })
    })
    return m
  }, [vocabularyPositions])

  const trajectoryVisits = useMemo(() => {
    const seen: number[] = []
    const set = new Set<number>()
    trajectory.steps.forEach(step => {
      const cid = tokenIdToCluster.get(step.token.id)
      if (cid !== undefined && !set.has(cid)) { set.add(cid); seen.push(cid) }
    })
    return seen
  }, [trajectory.steps, tokenIdToCluster])

  const toggleExpanded = (clusterId: number) => {
    setExpandedClusterIds(prev => {
      const next = new Set(prev)
      if (next.has(clusterId)) next.delete(clusterId)
      else next.add(clusterId)
      return next
    })
  }

  const handleAnnotate = async () => {
    setValidationLoading(true)
    setValidationError(null)
    try {
      const result = await api.validateVocabulary()
      setValidationResult(result)
    } catch (err: unknown) {
      setValidationError(err instanceof Error ? err.message : 'Annotation failed')
    } finally {
      setValidationLoading(false)
    }
  }

  // When highlightedClusterId is set from outside (e.g. clicking a cluster sphere in the 3D view),
  // expand its card and scroll to it.
  useEffect(() => {
    if (highlightedClusterId === null) return
    setExpandedClusterIds(prev => new Set([...prev, highlightedClusterId]))
    const el = itemRefs.current[highlightedClusterId]
    if (el && listRef.current) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [highlightedClusterId])

  const focusOnCluster = (clusterId: number) => {
    if (!vocabularyPositions) return
    const indices = tokenClusterIds
      .map((cid, i) => (cid === clusterId ? i : -1))
      .filter(i => i !== -1)
    if (indices.length === 0) return
    let sx = 0, sy = 0, sz = 0
    indices.forEach(i => {
      const [x, y, z] = vocabularyPositions.tokens[i].position
      sx += x; sy += y; sz += z
    })
    const n = indices.length
    const cx = sx / n, cy = sy / n, cz = sz / n
    let maxR = 0
    indices.forEach(i => {
      const [x, y, z] = vocabularyPositions.tokens[i].position
      const d = Math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
      if (d > maxR) maxR = d
    })
    const offset = Math.max(maxR * 1.5, 3)
    setCameraFocusTarget([cx + offset * 0.55, cy + offset * 0.55, cz + offset * 0.55])
  }

  const filteredClusters = clusters.filter(c => {
    if (!search) return true
    const term = search.toLowerCase()
    if (annotationMap.get(c.id)?.supersense?.toLowerCase().includes(term)) return true
    return c.topTokens.some(t => t.toLowerCase().includes(term))
  })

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

      <div className="sidebar-right-content" style={{ display: isOpen ? 'flex' : 'none' }}>

        {/* ── Header ─────────────────────────────────────── */}
        <div className="cluster-sidebar-header">
          <div className="cluster-sidebar-title-row">
            <h2>Clusters</h2>
            <span className="cluster-count-badge">{nClusters}</span>
          </div>

          <div className="cluster-noise-row">
            <span>Noise</span>
            <div className="cluster-noise-bar">
              <div style={{ width: pct(noiseFraction), background: '#555' }} />
            </div>
            <span>{pct(noiseFraction)}</span>
          </div>

          {/* WordNet annotation */}
          <div className="cluster-annotation-row">
            <button
              className={`cluster-annotate-btn ${validationLoading ? 'loading' : ''}`}
              onClick={handleAnnotate}
              disabled={validationLoading}
            >
              {validationLoading ? 'Annotating…' : 'Annotate with WordNet'}
            </button>
            {validationResult && (
              <span className="cluster-annotation-coverage">
                {pct(validationResult.metrics.wnLabelledTokens / totalTokens)} labelled
              </span>
            )}
          </div>
          {validationError && (
            <div className="cluster-annotation-error">{validationError}</div>
          )}

          {metrics && (
            <div className="cluster-metrics-strip">
              <span title="Normalised Mutual Information vs WordNet">NMI {fmt(metrics.nmi, 2)}</span>
              <span title="Adjusted Rand Index vs WordNet">ARI {fmt(metrics.ari, 2)}</span>
              {metrics.silhouette !== null && (
                <span title="Silhouette score on 3D positions">Sil {fmt(metrics.silhouette, 2)}</span>
              )}
            </div>
          )}
        </div>

        {/* ── Cluster list ─────────────────────────────── */}
        <div className="cluster-list-layer">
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
                    onClick={() => {
                      toggleExpanded(cid)
                      setHighlightedClusterId(highlightedClusterId === cid ? null : cid)
                    }}
                    title={ann?.supersense ?? `Cluster ${cid}`}
                  >
                    {ann?.supersense?.split('.')[1] ?? cid}
                  </button>
                )
              })}
            </div>
          )}

          <input
            className="cluster-search"
            placeholder="Filter by token or supersense…"
            value={search}
            onChange={e => setSearch(e.target.value)}
          />

          <div className="cluster-sidebar-list" ref={listRef}>
            {filteredClusters.map(cluster => {
              const ann = annotationMap.get(cluster.id)
              const isHighlighted = highlightedClusterId === cluster.id
              const isExpanded = expandedClusterIds.has(cluster.id)

              return (
                <div
                  key={cluster.id}
                  ref={(el) => { itemRefs.current[cluster.id] = el }}
                  className={`cluster-item ${isHighlighted ? 'highlighted' : ''}`}
                  onClick={() => {
                    toggleExpanded(cluster.id)
                    setHighlightedClusterId(isHighlighted && expandedClusterIds.has(cluster.id) ? null : cluster.id)
                  }}
                >
                  <div className="cluster-row-top">
                    <span
                      className="cluster-supersense"
                      style={ann?.supersense ? { color: supersenseCSSColor(ann.supersense) } : { color: '#555' }}
                    >
                      {ann?.supersense ?? `Cluster ${cluster.id}`}
                      {ann?.supersense && (
                        <span className="supersense-pct"> {pct(ann.pct)}</span>
                      )}
                    </span>
                    <span className="cluster-size">{cluster.size.toLocaleString()}</span>
                  </div>

                  {!isExpanded && (
                    <div className="cluster-tokens">
                      {cluster.topTokens.slice(0, 6).join(' · ')}
                    </div>
                  )}

                  {isExpanded && (
                    <div className="cluster-item-detail">
                      <div className="cluster-item-stats">
                        {cluster.size.toLocaleString()} tokens · {pct(cluster.size / totalTokens)} of vocab
                      </div>

                      <button
                        className="cluster-focus-btn"
                        onClick={e => { e.stopPropagation(); focusOnCluster(cluster.id) }}
                      >
                        Focus in 3D
                      </button>

                      {trajectoryVisits.includes(cluster.id) && (
                        <div>
                          <div className="cluster-item-section-label">Trajectory steps</div>
                          <div className="cluster-detail-steps">
                            {trajectory.steps
                              .filter(s => tokenIdToCluster.get(s.token.id) === cluster.id)
                              .map(s => (
                                <span key={s.step} className="cluster-step-chip">
                                  {s.token.text.replace(/ /g, '▁')}
                                </span>
                              ))
                            }
                          </div>
                        </div>
                      )}

                      <div>
                        <div className="cluster-item-section-label">Representative tokens</div>
                        <div className="cluster-token-grid">
                          {cluster.topTokens.map((tok, i) => {
                            const vocabInfo = tokenTextToVocab.get(tok)
                            const isHovered = vocabInfo ? hoveredVocabTokenId === vocabInfo.id : false
                            return (
                              <span
                                key={i}
                                className={`cluster-token-chip ${isHovered ? 'hovered' : ''}`}
                                onMouseEnter={() => { if (vocabInfo) setHoveredVocabTokenId(vocabInfo.id) }}
                                onMouseLeave={() => setHoveredVocabTokenId(null)}
                                onClick={e => {
                                  e.stopPropagation()
                                  if (vocabInfo) setCameraFocusTarget(vocabInfo.position)
                                }}
                              >
                                {tok}
                              </span>
                            )
                          })}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )
            })}
            {filteredClusters.length === 0 && (
              <div className="cluster-empty">No clusters match.</div>
            )}
          </div>
        </div>
      </div>
    </aside>
  )
}
