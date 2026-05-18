import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useStore } from '../hooks/useStore'
import { useResizable } from '../hooks/useResizable'
import { getClusterPaletteColor, supersenseCSSColor, formatTokenText } from '../utils/clusterColors'
import { api } from '../services/api'
import './ClusterSidebar.css'

function pct(v: number) { return (v * 100).toFixed(1) + '%' }
function fmt(v: number | null, decimals = 3) {
  return v === null ? '—' : v.toFixed(decimals)
}
function metricQuality(value: number | null, good: number, mid: number, active = true) {
  if (!active || value === null) return ''
  return value >= good ? 'metric-good' : value >= mid ? 'metric-mid' : 'metric-poor'
}

const ANNOTATOR_LABELS: Record<string, string> = {
  wordnet:    'WordNet',
  pos:        'POS Tags',
  token_type: 'Token Type',
}

export const ClusterSidebar: React.FC = () => {
  const clusterResult           = useStore(s => s.clusterResult)
  const annotationResult        = useStore(s => s.annotationResult)
  const validationResult        = useStore(s => s.validationResult)
  const vocabularyPositions     = useStore(s => s.vocabularyPositions)
  const trajectory              = useStore(s => s.trajectory)
  const selectedClusterIds      = useStore(s => s.selectedClusterIds)
  const setSelectedClusterIds   = useStore(s => s.setSelectedClusterIds)
  const toggleSelectedClusterId = useStore(s => s.toggleSelectedClusterId)
  const selectedStepIndices     = useStore(s => s.selectedStepIndices)
  const setSelectedStepIndices  = useStore(s => s.setSelectedStepIndices)
  const toggleSelectedStepIndex = useStore(s => s.toggleSelectedStepIndex)
  const setCameraFocusBounds    = useStore(s => s.setCameraFocusBounds)
  const annotationLoading       = useStore(s => s.annotationLoading)
  const annotationError         = useStore(s => s.annotationError)
  const validationLoading       = useStore(s => s.validationLoading)
  const validationError         = useStore(s => s.validationError)
  const setAnnotationResult     = useStore(s => s.setAnnotationResult)
  const setAnnotationLoading    = useStore(s => s.setAnnotationLoading)
  const setAnnotationError      = useStore(s => s.setAnnotationError)
  const setValidationResult     = useStore(s => s.setValidationResult)
  const setValidationLoading    = useStore(s => s.setValidationLoading)
  const setValidationError      = useStore(s => s.setValidationError)
  const hoveredVocabTokenId        = useStore(s => s.hoveredVocabTokenId)
  const setHoveredVocabTokenId     = useStore(s => s.setHoveredVocabTokenId)
  const selectedVocabTokenIds      = useStore(s => s.selectedVocabTokenIds)
  const setSelectedVocabTokenIds   = useStore(s => s.setSelectedVocabTokenIds)
  const toggleSelectedVocabTokenId = useStore(s => s.toggleSelectedVocabTokenId)

  const [isOpen, setIsOpen] = useState(true)
  const [search, setSearch] = useState('')
  const [expandedClusterIds, setExpandedClusterIds] = useState<Set<number>>(new Set())
  const [selectedAnnotator, setSelectedAnnotator] = useState<string>('wordnet')

  const listRef  = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<number, HTMLDivElement | null>>({})

  const { width, sidebarRef, handleMouseDown } = useResizable('ll-cluster-sidebar', 0.18, 'right')

  if (!clusterResult) return null

  const { clusters, tokenClusterIds, nClusters, noiseFraction, totalTokens } = clusterResult
  const metrics = validationResult?.metrics ?? null

  const annotationMap = useMemo(() => {
    const m = new Map<number, { supersense: string | null; pct: number }>()
    const source = annotationResult?.clusterAnnotations ?? validationResult?.clusterAnnotations
    source?.forEach(a => {
      m.set(a.clusterId, { supersense: a.dominantSupersense, pct: a.dominantSupersensePct })
    })
    return m
  }, [annotationResult, validationResult])

  const tokenIdToCluster = useMemo(() => {
    const m = new Map<number, number>()
    if (!vocabularyPositions) return m
    vocabularyPositions.tokens.forEach((tok, i) => {
      const cid = tokenClusterIds[i]
      if (cid !== -1) m.set(tok.id, cid)
    })
    return m
  }, [vocabularyPositions, tokenClusterIds])

  const clusterBoundsMap = useMemo(() => {
    const m = new Map<number, { centroid: [number, number, number]; radius: number }>()
    if (!vocabularyPositions) return m
    const accumulator = new Map<number, { sx: number; sy: number; sz: number; indices: number[] }>()
    tokenClusterIds.forEach((cid, i) => {
      if (cid === -1) return
      if (!accumulator.has(cid)) accumulator.set(cid, { sx: 0, sy: 0, sz: 0, indices: [] })
      const acc = accumulator.get(cid)!
      const [x, y, z] = vocabularyPositions.tokens[i].position
      acc.sx += x; acc.sy += y; acc.sz += z; acc.indices.push(i)
    })
    accumulator.forEach((acc, cid) => {
      const n = acc.indices.length
      const cx = acc.sx / n, cy = acc.sy / n, cz = acc.sz / n
      let maxR = 0
      acc.indices.forEach(i => {
        const [x, y, z] = vocabularyPositions.tokens[i].position
        const d = Math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        if (d > maxR) maxR = d
      })
      m.set(cid, { centroid: [cx, cy, cz], radius: Math.max(maxR, 1) })
    })
    return m
  }, [vocabularyPositions, tokenClusterIds])

  // cluster id → actual member tokens (avoids ambiguous text lookup)
  const clusterMembers = useMemo(() => {
    const members = new Map<number, Array<{ id: number; text: string; position: [number, number, number] }>>()
    if (!vocabularyPositions) return members
    vocabularyPositions.tokens.forEach((tok, i) => {
      const cid = tokenClusterIds[i]
      if (cid === -1) return
      if (!members.has(cid)) members.set(cid, [])
      members.get(cid)!.push({ id: tok.id, text: tok.text, position: tok.position })
    })
    return members
  }, [vocabularyPositions, tokenClusterIds])

  const trajectoryVisits = useMemo(() => {
    const seen: number[] = []
    const set = new Set<number>()
    trajectory.steps.forEach(step => {
      const cid = tokenIdToCluster.get(step.token.id)
      if (cid !== undefined && !set.has(cid)) { set.add(cid); seen.push(cid) }
    })
    return seen
  }, [trajectory.steps, tokenIdToCluster])

  // Clear stale results when annotator changes so prior labels don't mislead
  useEffect(() => {
    setAnnotationResult(null)
    setValidationResult(null)
    setAnnotationError(null)
    setValidationError(null)
  }, [selectedAnnotator]) // eslint-disable-line react-hooks/exhaustive-deps

  const handleAnnotate = async () => {
    setAnnotationLoading(true)
    setAnnotationError(null)
    try {
      const result = await api.annotateVocabulary(selectedAnnotator)
      setAnnotationResult(result)
    } catch (err: unknown) {
      setAnnotationError(err instanceof Error ? err.message : 'Annotation failed')
    } finally {
      setAnnotationLoading(false)
    }
  }

  const handleValidate = async () => {
    setValidationLoading(true)
    setValidationError(null)
    try {
      const result = await api.validateVocabulary(selectedAnnotator)
      setAnnotationResult({
        annotator: selectedAnnotator,
        clusterAnnotations: result.clusterAnnotations,
        wnLabelledTokens: result.metrics.wnLabelledTokens,
        totalTokens,
      })
      setValidationResult(result)
    } catch (err: unknown) {
      setValidationError(err instanceof Error ? err.message : 'Validation failed')
    } finally {
      setValidationLoading(false)
    }
  }

  // When selectedClusterIds changes (e.g. from a trajectory-visit chip click), expand new selections and scroll to them.
  const prevSelectedRef = useRef<number[]>([])
  useEffect(() => {
    const prev = prevSelectedRef.current
    const added = selectedClusterIds.filter(id => !prev.includes(id))
    prevSelectedRef.current = selectedClusterIds
    if (added.length === 0) return
    setExpandedClusterIds(p => new Set([...p, ...added]))
    const firstAdded = added[0]
    const el = itemRefs.current[firstAdded]
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [selectedClusterIds])

  const focusOnCluster = (clusterId: number) => {
    const bounds = clusterBoundsMap.get(clusterId)
    if (bounds) setCameraFocusBounds(bounds)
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

          {/* Annotator selector + actions */}
          <div className="cluster-annotation-row">
            <select
              className="cluster-annotator-select"
              value={selectedAnnotator}
              onChange={e => setSelectedAnnotator(e.target.value)}
              disabled={annotationLoading || validationLoading}
            >
              {Object.entries(ANNOTATOR_LABELS).map(([key, label]) => (
                <option key={key} value={key}>{label}</option>
              ))}
            </select>
            <button
              className={`cluster-annotate-btn ${annotationLoading ? 'loading' : ''}`}
              onClick={handleAnnotate}
              disabled={annotationLoading || validationLoading}
            >
              {annotationLoading ? 'Annotating…' : 'Annotate'}
            </button>
            <button
              className={`cluster-annotate-btn ${validationLoading ? 'loading' : ''}`}
              onClick={handleValidate}
              disabled={annotationLoading || validationLoading}
            >
              {validationLoading ? 'Validating…' : 'Validate'}
            </button>
          </div>
          {annotationResult && (
            <div className="cluster-annotation-coverage">
              {selectedAnnotator === 'token_type'
                ? '100% coverage'
                : `${pct(annotationResult.wnLabelledTokens / totalTokens)} labelled`}
            </div>
          )}
          {annotationError && (
            <div className="cluster-annotation-error">{annotationError}</div>
          )}
          {validationError && (
            <div className="cluster-annotation-error">{validationError}</div>
          )}

          {metrics && (
            <div className="metrics-grid">
              <div
                className={`metric-card ${metricQuality(metrics.nmi, 0.5, 0.25, selectedAnnotator === 'wordnet')}`}
                title={`Normalised Mutual Information — cluster alignment with ${ANNOTATOR_LABELS[selectedAnnotator] ?? selectedAnnotator} labels. Range [0–1]; higher is better. Thresholds (green/yellow) are calibrated for WordNet only.`}
              >
                <span className="metric-label">NMI</span>
                <span className="metric-value">{fmt(metrics.nmi, 2)}</span>
                <span className="metric-sub">vs {ANNOTATOR_LABELS[selectedAnnotator] ?? selectedAnnotator} [0–1]</span>
              </div>
              <div
                className={`metric-card ${metricQuality(metrics.ari, 0.5, 0.25, selectedAnnotator === 'wordnet')}`}
                title={`Adjusted Rand Index — cluster/${ANNOTATOR_LABELS[selectedAnnotator] ?? selectedAnnotator} agreement corrected for chance. Range [−1–1]; higher is better (0 = random). Thresholds calibrated for WordNet only.`}
              >
                <span className="metric-label">ARI</span>
                <span className="metric-value">{fmt(metrics.ari, 2)}</span>
                <span className="metric-sub">vs {ANNOTATOR_LABELS[selectedAnnotator] ?? selectedAnnotator} [−1–1]</span>
              </div>
              {metrics.silhouette !== null && (
                <div
                  className={`metric-card ${metricQuality(metrics.silhouette, 0.5, 0.25)}`}
                  title="Silhouette score — how well-separated clusters are in 3D UMAP space. Range [−1–1]; higher means tighter, better-separated clusters."
                >
                  <span className="metric-label">Silhouette</span>
                  <span className="metric-value">{fmt(metrics.silhouette, 2)}</span>
                  <span className="metric-sub">3D UMAP [−1–1]</span>
                </div>
              )}
              {metrics.calinskiHarabasz !== null && (
                <div
                  className={`metric-card ${metricQuality(metrics.calinskiHarabasz, 500, 100)}`}
                  title="Calinski-Harabász index — ratio of between-cluster to within-cluster variance in 3D UMAP space. Higher is better; no fixed upper bound."
                >
                  <span className="metric-label">CH index</span>
                  <span className="metric-value">{fmt(metrics.calinskiHarabasz, 0)}</span>
                  <span className="metric-sub">3D UMAP, higher=better</span>
                </div>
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
                    style={{ borderColor: getClusterPaletteColor(cid, clusterResult.clusters) }}
                    onClick={() => setSelectedClusterIds([cid])}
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
            placeholder="Filter by token or label…"
            value={search}
            onChange={e => setSearch(e.target.value)}
          />

          <div className="cluster-sidebar-list" ref={listRef}>
            {filteredClusters.map(cluster => {
              const ann = annotationMap.get(cluster.id)
              const isHighlighted = selectedClusterIds.includes(cluster.id)
              const isExpanded = expandedClusterIds.has(cluster.id)

              return (
                <div
                  key={cluster.id}
                  ref={(el) => { itemRefs.current[cluster.id] = el }}
                  className={`cluster-item ${isHighlighted ? 'highlighted' : ''}`}
                >
                  <div
                    className="cluster-row-top"
                    onClick={(e) => {
                      const multi = e.ctrlKey || e.metaKey
                      if (multi) {
                        toggleSelectedClusterId(cluster.id)
                        setExpandedClusterIds(prev => {
                          const next = new Set(prev)
                          next.add(cluster.id)
                          return next
                        })
                      } else {
                        setSelectedClusterIds([cluster.id])
                        setExpandedClusterIds(prev => {
                          const next = new Set(prev)
                          if (next.has(cluster.id)) next.delete(cluster.id)
                          else next.add(cluster.id)
                          return next
                        })
                      }
                    }}
                    style={{ cursor: 'pointer' }}
                  >
                    <span
                      className="cluster-id-badge"
                      style={{ borderColor: getClusterPaletteColor(cluster.id, clusterResult.clusters) }}
                    >
                      {cluster.id}
                    </span>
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
                    {vocabularyPositions && (
                      <button
                        className="cluster-focus-btn"
                        title="Focus camera on this cluster"
                        onClick={e => { e.stopPropagation(); focusOnCluster(cluster.id) }}
                      >
                        ⊙
                      </button>
                    )}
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

                      {trajectoryVisits.includes(cluster.id) && (
                        <div>
                          <div className="cluster-item-section-label">Trajectory steps</div>
                          <div className="cluster-detail-steps">
                            {trajectory.steps
                              .filter(s => tokenIdToCluster.get(s.token.id) === cluster.id)
                              .map(s => {
                                const isSelected = selectedStepIndices.includes(s.step)
                                return (
                                  <button
                                    key={s.step}
                                    className={`cluster-step-chip ${isSelected ? 'selected' : ''}`}
                                    title={`Step ${s.step + 1}: ${s.token.text}`}
                                    onClick={e => {
                                      e.stopPropagation()
                                      if (e.ctrlKey || e.metaKey) {
                                        toggleSelectedStepIndex(s.step)
                                      } else {
                                        setSelectedStepIndices([s.step])
                                      }
                                    }}
                                  >
                                    <span className="cluster-step-num">{s.step + 1}</span>
                                    <span className="cluster-step-token">{s.token.text.replace(/ /g, '▁')}</span>
                                  </button>
                                )
                              })
                            }
                          </div>
                        </div>
                      )}

                      <div>
                        <div className="cluster-item-section-label">
                          Tokens
                          <span className="cluster-token-count">
                            {cluster.topTokens.length < cluster.size
                              ? ` (${cluster.topTokens.length} of ${cluster.size.toLocaleString()})`
                              : ` (${cluster.size.toLocaleString()})`}
                          </span>
                        </div>
                        <div className="cluster-token-grid">
                          {clusterMembers.get(cluster.id)?.slice(0, 100).map((tok) => {
                            const isHovered = hoveredVocabTokenId === tok.id
                            const isSelected = selectedVocabTokenIds.includes(tok.id)
                            return (
                              <span
                                key={tok.id}
                                className={`cluster-token-chip ${isHovered ? 'hovered' : ''} ${isSelected ? 'selected' : ''}`}
                                onMouseEnter={() => setHoveredVocabTokenId(tok.id)}
                                onMouseLeave={() => setHoveredVocabTokenId(null)}
                                onClick={e => {
                                  e.stopPropagation()
                                  if (e.ctrlKey || e.metaKey) {
                                    toggleSelectedVocabTokenId(tok.id)
                                  } else {
                                    setSelectedVocabTokenIds([tok.id])
                                  }
                                }}
                              >
                                {formatTokenText(tok.text)}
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
