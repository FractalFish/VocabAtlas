import React, { useState, useEffect, useRef } from 'react'
import { useStore } from '../hooks/useStore'
import './TrajectorySidebar.css'

const TrajectorySidebar: React.FC = () => {
  const { trajectory } = useStore()
  const [searchTerm, setSearchTerm] = useState('')
  const [isOpen, setIsOpen] = useState(true)
  const listRef = useRef<HTMLDivElement>(null)

  // Auto-scroll to bottom when new steps are added and user is not searching
  useEffect(() => {
    if (!searchTerm && listRef.current && isOpen) {
      listRef.current.scrollTop = listRef.current.scrollHeight
    }
  }, [trajectory.steps, searchTerm, isOpen])

  if (trajectory.steps.length === 0 && !trajectory.isGenerating && !trajectory.prompt) {
    return null; // Don't show the sidebar if no trajectory exists
  }

  const formatProbability = (prob: number) => {
    return (prob * 100).toFixed(2) + '%'
  }

  const filteredSteps = trajectory.steps.filter(step => {
    if (!searchTerm) return true
    const term = searchTerm.toLowerCase()
    
    // Check main token
    if (step.token.text.toLowerCase().includes(term)) return true
    
    // Check top K tokens
    if (step.topKTokens.some(t => t.text.toLowerCase().includes(term))) return true
    
    return false
  })

  return (
    <aside className={`sidebar-right ${isOpen ? '' : 'collapsed'}`}>
      <div className="sidebar-right-toggle">
        <button className="sidebar-right-toggle-btn" onClick={() => setIsOpen(!isOpen)}>
          {isOpen ? '▸ Collapse' : '◂'}
        </button>
      </div>

      <div className="sidebar-right-content" style={{ display: isOpen ? 'flex' : 'none' }}>
        <div className="trajectory-sidebar-header">
          <h2>Generated Tokens</h2>
          <input
            type="text"
            className="trajectory-search"
            placeholder="Search tokens..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
          {trajectory.prompt && (
            <div style={{ fontSize: '0.8rem', color: '#888', marginTop: '0.5rem', fontStyle: 'italic' }}>
              Prompt: "{trajectory.prompt}"
            </div>
          )}
        </div>

        <div className="trajectory-list" ref={listRef}>
          {trajectory.steps.length === 0 && trajectory.isGenerating ? (
            <div className="trajectory-empty">Generating...</div>
          ) : filteredSteps.length === 0 && searchTerm ? (
            <div className="trajectory-empty">No matching tokens found.</div>
          ) : (
            filteredSteps.map((step) => {
              const isMatch = searchTerm && step.token.text.toLowerCase().includes(searchTerm.toLowerCase());
              return (
                <div 
                  key={step.step} 
                  className={`trajectory-item ${isMatch ? 'highlight' : ''}`}
                >
                  <div className="trajectory-item-header">
                    <span className="trajectory-step">Step {step.step + 1}</span>
                    <span className="trajectory-probability">{formatProbability(step.token.probability)}</span>
                  </div>
                  <div>
                    <span className="trajectory-token">
                      {step.token.text.replace(/ /g, '\u2581').replace(/\n/g, '\\n')}
                    </span>
                  </div>
                  
                  {step.topKTokens.length > 1 && (
                    <div className="trajectory-alternatives">
                      Top Alternatives:
                      <ul>
                        {step.topKTokens.slice(1, 5).map((alt, idx) => (
                          <li key={idx} style={{ 
                            color: searchTerm && alt.text.toLowerCase().includes(searchTerm.toLowerCase()) ? '#646cff' : 'inherit'
                          }}>
                            <span>{alt.text.replace(/ /g, '\u2581').replace(/\n/g, '\\n')}</span>
                            <span>{formatProbability(alt.probability)}</span>
                          </li>
                        ))}
                      </ul>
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
