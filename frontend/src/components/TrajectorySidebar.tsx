import React, { useState, useEffect, useRef, useMemo } from 'react'
import { useStore } from '../hooks/useStore'
import { useResizable } from '../hooks/useResizable'
import { getClusterPaletteColor, supersenseCSSColor, shortLabel, pathTooltip } from '../utils/clusterColors'
import './TrajectorySidebar.css'

function formatProbability(prob: number): string {
  return (prob * 100).toFixed(2) + '%'
}

const TrajectorySidebar: React.FC = () => {
  const {
    trajectory,
    selectedStepIndex,
    setCameraFocusTarget,
    refocusTrajectory,
    clearTrajectory,
    hoveredStepIndex,
    setHoveredStepIndex,
    hoveredAltToken,
    setHoveredAltToken,
    selectedStepIndices,
    toggleSelectedStepIndex,
    selectedAltTokenPairs,
    toggleSelectedAltTokenPair,
    visualizationParams,
  } = useStore()

  const { width: rightWidth, sidebarRef: rightSidebarRef, handleMouseDown: rightResizeDown } = useResizable('ll-right-sidebar', 0.18, 'right')

  const clusterResult          = useStore(s => s.clusterResult)
  const annotationResult       = useStore(s => s.annotationResult)
  const validationResult       = useStore(s => s.validationResult)
  const vocabularyPositions    = useStore(s => s.vocabularyPositions)
  const selectedClusterIds      = useStore(s => s.selectedClusterIds)
  const setSelectedClusterIds   = useStore(s => s.setSelectedClusterIds)

  // token id → {clusterId, supersense, path}
  const tokenClusterInfo = useMemo(() => {
    const m = new Map<number, { clusterId: number; supersense: string | null; path: string[] | null }>()
    if (!clusterResult || !vocabularyPositions) return m
    const annMap = new Map<number, { supersense: string | null; path: string[] | null }>()
    const annotationSource = annotationResult?.clusterAnnotations ?? validationResult?.clusterAnnotations
    annotationSource?.forEach(a => annMap.set(a.clusterId, { supersense: a.dominantSupersense, path: a.dominantPath ?? null }))
    vocabularyPositions.tokens.forEach((tok, i) => {
      const cid = clusterResult.tokenClusterIds[i]
      if (cid !== -1) {
        const ann = annMap.get(cid)
        m.set(tok.id, { clusterId: cid, supersense: ann?.supersense ?? null, path: ann?.path ?? null })
      }
    })
    return m
  }, [clusterResult, annotationResult, validationResult, vocabularyPositions])

  const [searchTerm, setSearchTerm] = useState('')
  const [isOpen, setIsOpen] = useState(true)
  const [expandedSteps, setExpandedSteps] = useState<Set<number>>(new Set())
  const listRef = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Record<number, HTMLDivElement | null>>({})

  const toggleExpanded = (stepIdx: number) => {
    setExpandedSteps(prev => {
      const next = new Set(prev)
      if (next.has(stepIdx)) next.delete(stepIdx)
      else next.add(stepIdx)
      return next
    })
  }

  // Auto-scroll to bottom during generation when not searching
  useEffect(() => {
    if (!searchTerm && listRef.current && isOpen && trajectory.isGenerating) {
      listRef.current.scrollTop = listRef.current.scrollHeight
    }
  }, [trajectory.steps, searchTerm, isOpen, trajectory.isGenerating])

  // When a main node is clicked in the 3D view, expand and scroll to that card
  useEffect(() => {
    if (selectedStepIndex === null) return
    setExpandedSteps(prev => new Set([...prev, selectedStepIndex]))
    const el = itemRefs.current[selectedStepIndex]
    if (el && listRef.current) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [selectedStepIndex])

  // When an alt token is clicked in the 3D view, expand and scroll to its parent step card
  useEffect(() => {
    if (selectedAltTokenPairs.length === 0) return
    const last = selectedAltTokenPairs[selectedAltTokenPairs.length - 1]
    setExpandedSteps(prev => new Set([...prev, last.stepIndex]))
    const el = itemRefs.current[last.stepIndex]
    if (el && listRef.current) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [selectedAltTokenPairs])

  if (trajectory.steps.length === 0 && !trajectory.isGenerating && !trajectory.prompt) {
    return null
  }

  const filteredSteps = trajectory.steps.filter(step => {
    if (!searchTerm) return true
    const term = searchTerm.toLowerCase()
    return (
      step.token.text.toLowerCase().includes(term) ||
      step.topKTokens.some(t => t.text.toLowerCase().includes(term))
    )
  })

  return (
    <aside
      ref={(el) => { rightSidebarRef.current = el }}
      className={`sidebar-right ${isOpen ? '' : 'collapsed'}`}
      style={isOpen ? { width: rightWidth, minWidth: rightWidth, transition: 'none' } : undefined}
    >
      {isOpen && <div className="resize-handle resize-handle--left" onMouseDown={rightResizeDown} />}
      <div className="sidebar-right-toggle">
        <button className="sidebar-right-toggle-btn" onClick={() => setIsOpen(!isOpen)}>
          {isOpen ? '▸ Collapse' : '◂'}
        </button>
      </div>

      <div className="sidebar-right-content" style={{ display: isOpen ? 'flex' : 'none' }}>
        <div className="trajectory-sidebar-header">
          <div className="trajectory-sidebar-title-row">
            <h2>Generated Tokens</h2>
            <div className="trajectory-header-actions">
              <button
                className="refocus-btn"
                onClick={() => refocusTrajectory()}
                title="Re-centre camera on trajectory"
              >
                Re-focus
              </button>
              <button
                className="clear-trajectory-btn"
                onClick={clearTrajectory}
                title="Clear trajectory"
              >
                Clear
              </button>
            </div>
          </div>
          <input
            type="text"
            className="trajectory-search"
            placeholder="Search tokens…"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
          {trajectory.prompt && (
            <div className="trajectory-prompt-label">
              "{trajectory.prompt}"
            </div>
          )}
        </div>

        <div className="trajectory-list" ref={listRef}>
          {trajectory.steps.length === 0 && trajectory.isGenerating ? (
            <div className="trajectory-empty">Generating…</div>
          ) : filteredSteps.length === 0 && searchTerm ? (
            <div className="trajectory-empty">No matching tokens.</div>
          ) : (
            filteredSteps.map((step) => {
              const isExpanded = expandedSteps.has(step.step)
              const isAnySelected = selectedStepIndices.includes(step.step) || selectedStepIndex === step.step
              const isSearchMatch = !!searchTerm && step.token.text.toLowerCase().includes(searchTerm.toLowerCase())
              const position = step.position3d
              const isCardHovered = hoveredStepIndex === step.step && !isAnySelected

              return (
                <div
                  key={step.step}
                  ref={(el) => { itemRefs.current[step.step] = el }}
                  className={`trajectory-item ${isAnySelected ? 'selected' : ''} ${isSearchMatch ? 'highlight' : ''} ${isCardHovered ? 'hovered' : ''}`}
                  onMouseEnter={() => setHoveredStepIndex(step.step)}
                  onMouseLeave={() => setHoveredStepIndex(null)}
                  onClick={(e) => {
                    if (e.ctrlKey || e.metaKey) {
                      toggleSelectedStepIndex(step.step)
                      setExpandedSteps(prev => { const next = new Set(prev); next.add(step.step); return next })
                    } else {
                      toggleExpanded(step.step)
                    }
                  }}
                >
                  <div className="trajectory-item-header">
                    <span className="trajectory-step">Step {step.step + 1}</span>
                    <div className="trajectory-item-meta">
                      <span className="trajectory-probability">{formatProbability(step.token.probability)}</span>
                      {(() => {
                        const info = tokenClusterInfo.get(step.token.id)
                        if (!info) return null
                        const isHl = selectedClusterIds.includes(info.clusterId)
                        const label = shortLabel(info.supersense) || `C${info.clusterId}`
                        return (
                          <>
                            {info.clusterId !== -1 && (
                              <button
                                className="trajectory-cluster-id-badge"
                                title={`Vocabulary cluster ${info.clusterId} — based on the token's static embedding, not the trajectory position shown in the 3D view`}
                                onClick={e => {
                                  e.stopPropagation()
                                  setSelectedClusterIds(isHl ? [] : [info.clusterId])
                                }}
                              >
                                {info.clusterId}
                              </button>
                            )}
                            {info.clusterId === -1 && (
                              <span className="trajectory-noise-badge" title="Token not assigned to any cluster (noise)">noise</span>
                            )}
                            <button
                              className={`trajectory-cluster-badge ${isHl ? 'active' : ''}`}
                              style={{
                                color: supersenseCSSColor(info.supersense),
                                borderColor: isHl ? getClusterPaletteColor(info.clusterId, clusterResult?.clusters ?? []) : undefined,
                              }}
                              onClick={e => {
                                e.stopPropagation()
                                setSelectedClusterIds(isHl ? [] : [info.clusterId])
                              }}
                              title={`${pathTooltip(info.supersense, info.path) || `Cluster ${info.clusterId}`}\n(static embedding cluster — not the trajectory position)`}
                            >
                              {label}
                            </button>
                          </>
                        )
                      })()}
                    </div>
                    <button
                      className="trajectory-focus-btn"
                      title="Focus camera on this node"
                      onClick={e => {
                        e.stopPropagation()
                        const isInputEmbedding = vocabularyPositions?.embeddingSpace === 'input_embeddings'
                        let targetPos: [number, number, number] | null = null
                        if (isInputEmbedding && vocabularyPositions) {
                          const spread = visualizationParams.vocabSpread
                          const tokens = vocabularyPositions.tokens
                          const c = tokens.reduce(
                            (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
                            { x: 0, y: 0, z: 0 }
                          )
                          c.x /= tokens.length; c.y /= tokens.length; c.z /= tokens.length
                          const token = tokens.find(t => t.id === step.token.id)
                          if (token) {
                            targetPos = [
                              c.x + (token.position[0] - c.x) * spread,
                              c.y + (token.position[1] - c.y) * spread,
                              c.z + (token.position[2] - c.z) * spread,
                            ]
                          }
                        }
                        if (!targetPos && step.position3d && Array.isArray(step.position3d) && step.position3d.length === 3) {
                          targetPos = step.position3d as [number, number, number]
                        }
                        if (targetPos) setCameraFocusTarget(targetPos)
                      }}
                    >
                      ⊙
                    </button>
                  </div>
                  <div>
                    <span className="trajectory-token">
                      {step.token.text.replace(/ /g, '\u2581').replace(/\n/g, '\\n')}
                    </span>
                  </div>

                  {/* Expanded detail — shown when this card is expanded */}
                  {isExpanded && (
                    <div className="trajectory-item-detail">
                      <div className="detail-row">
                        <span className="detail-label">Token ID</span>
                        <span>{step.token.id}</span>
                      </div>
                      {step.entropy !== undefined && (
                        <div className="detail-row">
                          <span className="detail-label">Entropy</span>
                          <span>{step.entropy.toFixed(4)} <small>(lower = more confident)</small></span>
                        </div>
                      )}
                      {position && (
                        <div className="detail-row">
                          <span className="detail-label">Position</span>
                          <span className="position-value">
                            {position[0].toFixed(2)}, {position[1].toFixed(2)}, {position[2].toFixed(2)}
                          </span>
                        </div>
                      )}
                      {step.topKTokens.length > 0 && (() => {
                        // Exclude the chosen token — it's already shown as the step header
                        const tokens = step.topKTokens.filter(t => t.id !== step.token.id)
                        if (tokens.length === 0) return null
                        const maxLogit = Math.max(...tokens.map(t => t.logit))
                        const minLogit = Math.min(...tokens.map(t => t.logit))
                        const logitRange = maxLogit - minLogit || 1
                        return (
                          <div className="detail-alternatives">
                            <span className="detail-label">Top alternatives</span>
                            <ul>
                              {tokens.map((t, idx) => {
                                const barWidth = ((t.logit - minLogit) / logitRange) * 100
                                const isChosen = t.id === step.token.id
                                const isAltSelected = selectedAltTokenPairs.some(p => p.stepIndex === step.step && p.tokenId === t.id)
                                const isAltHovered = hoveredAltToken?.stepIndex === step.step && hoveredAltToken?.tokenId === t.id
                                return (
                                  <li
                                    key={idx}
                                    className={[
                                      isChosen ? 'alt-chosen' : '',
                                      isAltHovered ? 'alt-hovered' : '',
                                      isAltSelected && !isAltHovered ? 'alt-multi-selected' : '',
                                    ].filter(Boolean).join(' ')}
                                    onMouseEnter={() => setHoveredAltToken({ stepIndex: step.step, tokenId: t.id })}
                                    onMouseLeave={() => setHoveredAltToken(null)}
                                    onClick={(e) => { if (e.ctrlKey || e.metaKey) { e.stopPropagation(); toggleSelectedAltTokenPair({ stepIndex: step.step, tokenId: t.id }) } }}
                                  >
                                    <span className="alt-token">
                                      {t.text.replace(/ /g, '\u2581').replace(/\n/g, '\\n') || '[sp]'}
                                    </span>
                                    <div className="alt-bar-wrap">
                                      <div
                                        className={`alt-bar ${isChosen ? 'alt-bar-chosen' : ''}`}
                                        style={{ width: `${barWidth}%` }}
                                      />
                                    </div>
                                    <span className="alt-prob">{formatProbability(t.probability)}</span>
                                  </li>
                                )
                              })}
                            </ul>
                          </div>
                        )
                      })()}

                    </div>
                  )}
                </div>
              )
            })
          )}
        </div>
      </div>
    </aside>
  )
}

export default TrajectorySidebar
