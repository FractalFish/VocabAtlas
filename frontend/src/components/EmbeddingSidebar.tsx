import React, { useState, useMemo } from 'react'
import { useStore } from '../hooks/useStore'
import { formatTokenText } from '../utils/clusterColors'
import './EmbeddingSidebar.css'

const NEIGHBOR_COUNT = 8

function distSq(a: [number, number, number], b: [number, number, number]): number {
  return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
}

const EmbeddingSidebar: React.FC = () => {
  const {
    embeddings,
    selectedEmbedding,
    setSelectedEmbedding,
    vocabularyPositions,
  } = useStore()

  const [isOpen, setIsOpen] = useState(true)

  const emb = selectedEmbedding !== null
    ? embeddings.find(e => e.id === selectedEmbedding) ?? null
    : null

  const nearestNeighbors = useMemo(() => {
    if (!emb || !emb.position || !vocabularyPositions) return []
    const pos = emb.position
    return [...vocabularyPositions.tokens]
      .map(t => ({ token: t, d2: distSq(t.position, pos) }))
      .sort((a, b) => a.d2 - b.d2)
      .slice(0, NEIGHBOR_COUNT)
      .map(({ token, d2 }) => ({ token, dist: Math.sqrt(d2) }))
  }, [emb, vocabularyPositions])

  if (!emb) return null

  return (
    <aside className={`sidebar-right ${isOpen ? '' : 'collapsed'}`}>
      <div className="sidebar-right-toggle">
        <button className="sidebar-right-toggle-btn" onClick={() => setIsOpen(!isOpen)}>
          {isOpen ? '▸ Collapse' : '◂'}
        </button>
      </div>

      <div className="sidebar-right-content" style={{ display: isOpen ? 'flex' : 'none' }}>
        <div className="trajectory-sidebar-header">
          <div className="trajectory-sidebar-title-row">
            <h2>Embedding</h2>
            <button
              className="clear-trajectory-btn"
              onClick={() => setSelectedEmbedding(null)}
              title="Deselect embedding"
            >
              Deselect
            </button>
          </div>
        </div>

        <div className="embedding-card">
          <div className="embedding-text">
            {emb.text}
          </div>

          <div className="detail-row">
            <span className="detail-label">Dimensions</span>
            <span>{emb.vector.length}</span>
          </div>

          {emb.model && (
            <div className="detail-row">
              <span className="detail-label">Model</span>
              <span className="embedding-model-name">{emb.model}</span>
            </div>
          )}

          {emb.provider && (
            <div className="detail-row">
              <span className="detail-label">Provider</span>
              <span>{emb.provider}</span>
            </div>
          )}

          {emb.position ? (
            <div className="detail-row">
              <span className="detail-label">Position</span>
              <span className="position-value">
                {emb.position[0].toFixed(2)}, {emb.position[1].toFixed(2)}, {emb.position[2].toFixed(2)}
              </span>
            </div>
          ) : (
            <div className="detail-row embedding-unpositioned">
              <span className="detail-label">Position</span>
              <span>Not positioned — load vocabulary first</span>
            </div>
          )}
        </div>

        {nearestNeighbors.length > 0 && (
          <div className="embedding-neighbors">
            <div className="detail-label" style={{ marginBottom: '0.4rem' }}>Nearest vocabulary tokens</div>
            <ul className="neighbor-list">
              {nearestNeighbors.map(({ token, dist }) => (
                <li key={token.id} className="neighbor-item">
                  <span className="alt-token">
                    {formatTokenText(token.text) || '[sp]'}
                  </span>
                  <span className="neighbor-dist">{dist.toFixed(3)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </aside>
  )
}

export default EmbeddingSidebar
