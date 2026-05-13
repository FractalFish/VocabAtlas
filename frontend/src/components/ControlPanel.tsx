import { useState, useEffect, useRef, useMemo } from 'react'
import './ControlPanel.css'
import { api, type ModelMeta } from '../services/api'
import { useStore } from '../hooks/useStore'
import { DEFAULT_UMAP_PARAMS } from '../hooks/useStore'

interface ControlPanelProps {
  onGenerateTrajectory: (prompt: string) => void
  onLoadVocabulary: () => void
  loading: boolean
  isGeneratingTrajectory: boolean
  vocabularyLoading: boolean
  provider: string
  modelName: string
  onProviderChange: (provider: string) => void
  onModelChange: (model: string) => void
}

interface ModelOption {
  value: string
  label: string
  description?: string
  downloads: number | null
  likes: number | null
  used_storage: number | null
  num_parameters: number | null
}

interface ProviderOption {
  value: string
  label: string
}

type SortKey = 'name' | 'downloads' | 'params' | 'vocab_size'
type SortDir = 'asc' | 'desc'
interface SortEntry { key: SortKey; dir: SortDir }

// Fetch this many models from the server at once so sorting spans the full set
const FETCH_LIMIT = 100
const PAGE_SIZE = 15

function formatParamCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return n.toLocaleString()
}

// Inline SVG icons (no icon library needed)
function DownloadIcon({ size = 13 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <path d="M3 12.5h10M8 2v7.5M4.5 7L8 10.5 11.5 7" />
    </svg>
  )
}

function ParamsIcon({ size = 13 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <circle cx="8" cy="8" r="2" />
      <path d="M8 1.5v1.5M8 13v1.5M14.5 8H13M3 8H1.5M12.3 3.7l-1.1 1.1M4.8 11.2l-1.1 1.1M12.3 12.3l-1.1-1.1M4.8 4.8l-1.1-1.1" />
    </svg>
  )
}

function VocabIcon({ size = 13 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <path d="M3 2h5v12H3a1 1 0 01-1-1V3a1 1 0 011-1z" />
      <path d="M8 2h5a1 1 0 011 1v10a1 1 0 01-1 1H8V2z" />
      <line x1="4" y1="5.5" x2="7" y2="5.5" />
      <line x1="4" y1="8.5" x2="7" y2="8.5" />
    </svg>
  )
}

function CacheIcon({ size = 10 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="#4ade80" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <ellipse cx="8" cy="4" rx="6" ry="2.5" />
      <path d="M2 8c0 1.4 2.7 2.5 6 2.5s6-1.1 6-2.5" />
      <path d="M2 12c0 1.4 2.7 2.5 6 2.5s6-1.1 6-2.5" />
      <path d="M2 4v4M14 4v4M2 8v4M14 8v4" opacity=".3" />
    </svg>
  )
}

function CheckIcon({ size = 12 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="#4ade80" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <path d="M3 8l3.5 3.5L13 5" />
    </svg>
  )
}

function WarnIcon({ size = 12 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="#f59e0b" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ verticalAlign: 'middle' }}>
      <path d="M8 2L1 14h14L8 2z" />
      <line x1="8" y1="7" x2="8" y2="10" />
      <circle cx="8" cy="12" r="0.5" fill="#f59e0b" stroke="none" />
    </svg>
  )
}

/**
 * Sub-component for trajectory generation token limit controls.
 * Reads/writes directly to the Zustand store's generationParams.
 */
function TrajectoryTokenControls() {
  const generationParams = useStore(state => state.generationParams)
  const setGenerationParams = useStore(state => state.setGenerationParams)
  const setTrajectoryMaxTokens = useStore(state => state.setTrajectoryMaxTokens)
  const setUseCustomTokenLimit = useStore(state => state.setUseCustomTokenLimit)
  const setTemperature = useStore(state => state.setTemperature)
  const setTopK = useStore(state => state.setTopK)
  const setTopP = useStore(state => state.setTopP)

  const [stopSeqInput, setStopSeqInput] = useState(generationParams.stopSequences.join(', '))

  // Keep local input state in sync with the store if it changes elsewhere
  useEffect(() => {
    setStopSeqInput(generationParams.stopSequences.join(', '))
  }, [generationParams.stopSequences])

  const handleStopSeqBlur = () => {
    const sequences = stopSeqInput
      .split(',')
      .map(s => s.trim())
      .filter(s => s.length > 0)
      // Unescape common patterns: \n → newline, \t → tab
      .map(s => s.replace(/\\n/g, '\n').replace(/\\t/g, '\t'))
    setGenerationParams({ stopSequences: sequences })
  }

  return (
    <div className="trajectory-token-controls">
      <label className="token-toggle" id="token-limit-toggle">
        <span className="token-toggle-label">
          {generationParams.useCustomTokenLimit ? 'Custom token limit' : 'Dynamic (stop at completion)'}
        </span>
        <input
          type="checkbox"
          checked={generationParams.useCustomTokenLimit}
          onChange={(e) => setUseCustomTokenLimit(e.target.checked)}
          className="toggle-input"
        />
        <span className="toggle-switch" />
      </label>
      {generationParams.useCustomTokenLimit && (
        <div className="token-slider" id="max-tokens-slider">
          <div className="token-slider-header">
            <span className="token-slider-label">Max Tokens</span>
            <span className="token-slider-value">{generationParams.trajectoryMaxTokens}</span>
          </div>
          <input
            type="range"
            min={1}
            max={500}
            step={1}
            value={generationParams.trajectoryMaxTokens}
            onChange={(e) => setTrajectoryMaxTokens(parseInt(e.target.value, 10))}
            className="slider-input"
            aria-label="Max tokens for trajectory generation"
          />
          <div className="token-slider-range">
            <span>1</span>
            <span>500</span>
          </div>
        </div>
      )}

      <div className="stop-conditions">
        <span className="stop-conditions-label">Stop Conditions</span>

        <label className="token-toggle" id="repetition-toggle">
          <span className="token-toggle-label">Repetition detection</span>
          <input
            type="checkbox"
            checked={generationParams.enableRepetitionDetection}
            onChange={(e) => setGenerationParams({ enableRepetitionDetection: e.target.checked })}
            className="toggle-input"
          />
          <span className="toggle-switch" />
        </label>

        <div className="stop-seq-input" id="stop-sequences-input">
          <label className="token-slider-label" htmlFor="stop-seq-field">Stop sequences</label>
          <input
            id="stop-seq-field"
            type="text"
            value={stopSeqInput}
            onChange={(e) => setStopSeqInput(e.target.value)}
            onBlur={handleStopSeqBlur}
            onKeyDown={(e) => { if (e.key === 'Enter') handleStopSeqBlur() }}
            placeholder="e.g.  .,  \n,  <|endoftext|>"
            className="stop-seq-text-input"
          />
          <p className="hint">Comma-separated. Use \n for newline.</p>
        </div>
      </div>

      <div className="sampling-params">
        <span className="stop-conditions-label">Sampling Parameters</span>

        <div className="token-slider">
          <div className="token-slider-header">
            <span className="token-slider-label">Temperature</span>
            <span className="token-slider-value">{generationParams.temperature.toFixed(1)}</span>
          </div>
          <input
            type="range"
            min={0.0}
            max={2.0}
            step={0.1}
            value={generationParams.temperature}
            onChange={(e) => setTemperature(parseFloat(e.target.value))}
            className="slider-input"
            aria-label="Temperature for token sampling"
          />
          <div className="token-slider-range">
            <span>0.0</span>
            <span>2.0</span>
          </div>
          <p className="hint">0 = greedy, 2 = chaotic</p>
        </div>

        <div className="token-slider">
          <div className="token-slider-header">
            <span className="token-slider-label">Top-k</span>
            <span className="token-slider-value">{generationParams.topK}</span>
          </div>
          <input
            type="range"
            min={1}
            max={100}
            step={1}
            value={generationParams.topK}
            onChange={(e) => setTopK(parseInt(e.target.value, 10))}
            className="slider-input"
            aria-label="Top-k for token sampling"
          />
          <div className="token-slider-range">
            <span>1</span>
            <span>100</span>
          </div>
          <p className="hint">Number of candidate tokens</p>
        </div>

        <div className="token-slider">
          <div className="token-slider-header">
            <span className="token-slider-label">Top-p</span>
            <span className="token-slider-value">{generationParams.topP.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.01}
            max={1.0}
            step={0.01}
            value={generationParams.topP}
            onChange={(e) => setTopP(parseFloat(e.target.value))}
            className="slider-input"
            aria-label="Top-p (nucleus) for token sampling"
          />
          <div className="token-slider-range">
            <span>0.01</span>
            <span>1.00</span>
          </div>
          <p className="hint">Nucleus cutoff</p>
        </div>
      </div>
    </div>
  )
}

export default function ControlPanel({
  onGenerateTrajectory,
  onLoadVocabulary,
  loading,
  isGeneratingTrajectory,
  vocabularyLoading,
  provider,
  modelName,
  onProviderChange,
  onModelChange,
}: ControlPanelProps) {
  const umapParams = useStore(state => state.umapParams)
  const setUmapParams = useStore(state => state.setUmapParams)

  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')
  const [providers, setProviders] = useState<ProviderOption[]>([])
  const [allModels, setAllModels] = useState<ModelOption[]>([])
  const [isLoadingModels, setIsLoadingModels] = useState(false)
  const [selectedMeta, setSelectedMeta] = useState<ModelMeta | null>(null)
  const [modelMetas, setModelMetas] = useState<Map<string, ModelMeta | null>>(new Map())
  const [sortStack, setSortStack] = useState<SortEntry[]>([])
  const [hideIncompatible, setHideIncompatible] = useState(false)
  const [hideUncached, setHideUncached] = useState(false)
  const [page, setPage] = useState(0)
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [cachedRepos, setCachedRepos] = useState<Array<{ repo_id: string; size_bytes: number; last_accessed: string | null }>>([])
  const fetchedKeysRef = useRef<Set<string>>(new Set())

  // Reset everything when provider changes
  useEffect(() => {
    fetchedKeysRef.current = new Set()
    setModelMetas(new Map())
    setSortStack([])
    setPage(0)
  }, [provider])

  // Fetch providers on mount
  useEffect(() => {
    api.listProvidersWithInfo().then(setProviders).catch(console.error)
  }, [])

  // Fetch cached models once on mount (HF cache is shared across providers)
  useEffect(() => {
    api.getCachedModels().then(data => {
      setCachedRepos(data.repos)
    }).catch(console.error)
  }, [])

  const cachedRepoIds = useMemo(
    () => new Set(cachedRepos.map(r => r.repo_id)),
    [cachedRepos]
  )

  // Fetch the full batch of models (client handles pagination)
  const fetchModels = (newSearch: string = search) => {
    if (!provider) return
    setIsLoadingModels(true)
    api.listModels(provider, 0, FETCH_LIMIT, newSearch || undefined).then((modelList) => {
      setAllModels(modelList.map(m => ({ value: m.value, label: m.label, description: m.description, downloads: m.downloads, likes: m.likes, used_storage: m.used_storage, num_parameters: m.num_parameters })))
      setPage(0)
      setSearch(newSearch)
    }).catch(console.error).finally(() => setIsLoadingModels(false))
  }

  // Initial fetch and when provider changes
  useEffect(() => {
    if (!provider) return
    setSearch('')
    setSearchInput('')
    fetchModels('')
  }, [provider]) // eslint-disable-line react-hooks/exhaustive-deps

  // Keep selected model's meta in sync
  useEffect(() => {
    if (!provider || !modelName) { setSelectedMeta(null); return }
    const cached = modelMetas.get(modelName)
    if (cached) { setSelectedMeta(cached); return }
    api.getModelInfo(provider, modelName).then(setSelectedMeta)
  }, [provider, modelName, modelMetas])

  const handleSearch = () => fetchModels(searchInput)
  const handleSearchKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSearch()
  }

  const toggleSort = (key: SortKey) => {
    setSortStack(prev => {
      const existing = prev.find(s => s.key === key)
      if (!existing) return [...prev, { key, dir: 'asc' }]
      if (existing.dir === 'asc') return prev.map(s => s.key === key ? { ...s, dir: 'desc' } : s)
      return prev.filter(s => s.key !== key)
    })
    setPage(0)
  }

  const getSortIndicator = (key: SortKey): string => {
    const idx = sortStack.findIndex(s => s.key === key)
    if (idx === -1) return ''
    const arrow = sortStack[idx].dir === 'asc' ? '▲' : '▼'
    return sortStack.length > 1 ? `${arrow}${idx + 1}` : arrow
  }

  // Apply filter + sort to the full set, then paginate
  const sortedFiltered = useMemo(() => {
    let list = allModels

    if (hideIncompatible) {
      list = list.filter(m => modelMetas.get(m.value)?.compatible !== false)
    }

    if (hideUncached && provider === 'huggingface') {
      list = list.filter(m => cachedRepoIds.has(m.value))
    }

    if (sortStack.length === 0) return list

    return [...list].sort((a, b) => {
      for (const { key, dir } of sortStack) {
        let cmp = 0
        if (key === 'name') {
          cmp = a.label.localeCompare(b.label)
        } else if (key === 'downloads') {
          cmp = (a.downloads ?? -1) - (b.downloads ?? -1)
        } else if (key === 'params') {
          cmp = (a.num_parameters ?? modelMetas.get(a.value)?.num_parameters ?? -1) - (b.num_parameters ?? modelMetas.get(b.value)?.num_parameters ?? -1)
        } else if (key === 'vocab_size') {
          const va = modelMetas.get(a.value)?.vocab_size ?? -1
          const vb = modelMetas.get(b.value)?.vocab_size ?? -1
          cmp = va - vb
        }
        if (cmp !== 0) return dir === 'asc' ? cmp : -cmp
      }
      return 0
    })
  }, [allModels, modelMetas, sortStack, hideIncompatible, hideUncached, cachedRepoIds])

  const totalPages = Math.ceil(sortedFiltered.length / PAGE_SIZE)
  const displayModels = useMemo(
    () => sortedFiltered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE),
    [sortedFiltered, page]
  )

  const shouldHydrateAllMetadata = hideIncompatible || sortStack.some(({ key }) => key === 'params' || key === 'vocab_size')
  const metadataModels = useMemo(
    () => (shouldHydrateAllMetadata ? allModels : displayModels),
    [shouldHydrateAllMetadata, allModels, displayModels]
  )

  // Hydrate only the visible page by default, but fetch all rows when the current UI state depends on metadata.
  useEffect(() => {
    if (!provider || metadataModels.length === 0) return
    const toFetch = metadataModels.filter(m => {
      if (!m.value) return false
      const key = `${provider}:${m.value}`
      if (fetchedKeysRef.current.has(key)) return false
      fetchedKeysRef.current.add(key)
      return true
    })
    if (toFetch.length === 0) return
    Promise.allSettled(
      toFetch.map(m =>
        api.getModelInfo(provider, m.value).then(meta => {
          setModelMetas(prev => new Map(prev).set(m.value, meta))
        })
      )
    )
  }, [metadataModels, provider])

  const selectedModelLabel = allModels.find(m => m.value === modelName)?.label ?? modelName
  const selectedModelOption = allModels.find(m => m.value === modelName)
  const selectedParams = selectedMeta?.num_parameters ?? selectedModelOption?.num_parameters ?? null
  const selectedParamsLabel = selectedParams != null ? formatParamCount(selectedParams) : null
  const selectedVocabLabel = selectedMeta?.vocab_size != null ? selectedMeta.vocab_size.toLocaleString() : null

  const handleProviderChange = (newProvider: string) => {
    onProviderChange(newProvider)
    onModelChange('')
  }

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3>Model</h3>

        {/* Provider */}
        <div className="section-sublabel">Provider</div>
        <select
          value={provider}
          onChange={(e) => handleProviderChange(e.target.value)}
          className="provider-select"
        >
          {providers.map(p => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>

        {/* Selected model display */}
        <div className="selected-display selected-display--spaced">
          <span className="selected-label">Selected:</span>
          <span className="selected-model">{selectedModelLabel || 'None'}</span>
          {(selectedParamsLabel != null || selectedVocabLabel != null) && (
            <span className="selected-metrics">
              {selectedParamsLabel != null && (
                <span className="meta-badge">{selectedParamsLabel} params</span>
              )}
              {selectedVocabLabel != null && (
                <span className="meta-badge">{selectedVocabLabel} tokens</span>
              )}
            </span>
          )}
        </div>
        {selectedMeta && !selectedMeta.compatible && selectedMeta.compat_warnings.length > 0 && (
          <div className="compat-warning" title={selectedMeta.compat_warnings.join(' • ')}>
            ⚠ {selectedMeta.compat_warnings[0]}
          </div>
        )}
        {selectedMeta && (
          <div className="model-meta-grid">
            {selectedMeta.architecture && (
              <div className="model-meta-row">
                <span className="model-meta-label">Architecture</span>
                <span className="model-meta-value">{selectedMeta.architecture}</span>
              </div>
            )}
            {selectedMeta.hidden_size != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Hidden dim</span>
                <span className="model-meta-value">{selectedMeta.hidden_size.toLocaleString()}</span>
              </div>
            )}
            {selectedMeta.num_parameters != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Parameters</span>
                <span className="model-meta-value">
                  {selectedMeta.num_parameters >= 1e9
                    ? `${(selectedMeta.num_parameters / 1e9).toFixed(2)}B`
                    : selectedMeta.num_parameters >= 1e6
                      ? `${(selectedMeta.num_parameters / 1e6).toFixed(1)}M`
                      : selectedMeta.num_parameters.toLocaleString()}
                </span>
              </div>
            )}
            {selectedMeta.max_position_embeddings != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Max context</span>
                <span className="model-meta-value">{selectedMeta.max_position_embeddings.toLocaleString()} tokens</span>
              </div>
            )}
          </div>
        )}

        {/* Search and filter */}
        <div className="model-search">
          <input
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            onKeyDown={handleSearchKeyDown}
            placeholder="Search models..."
            className="search-input"
          />
          <button type="button" onClick={handleSearch} className="search-btn">
            Search
          </button>
        </div>

        <div className="filter-row">
          <label className="filter-toggle">
            <input
              type="checkbox"
              checked={hideIncompatible}
              onChange={(e) => { setHideIncompatible(e.target.checked); setPage(0) }}
            />
            Hide incompatible
          </label>

          <label className="filter-toggle">
            <input
              type="checkbox"
              checked={hideUncached}
              disabled={provider !== 'huggingface'}
              onChange={(e) => { setHideUncached(e.target.checked); setPage(0) }}
            />
            Cached only
          </label>
        </div>

        {/* Model list */}
        <div className="model-list-container">
          <table className="model-list">
            <thead>
              <tr>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('name')}>
                    Name <span className="sort-indicator">{getSortIndicator('name')}</span>
                  </button>
                </th>
                <th className="th-indicators"></th>
                <th>
                  <button type="button" className="sort-btn" title="Downloads" onClick={() => toggleSort('downloads')}>
                    <DownloadIcon /> <span className="sort-indicator">{getSortIndicator('downloads')}</span>
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" title="Parameters" onClick={() => toggleSort('params')}>
                    <ParamsIcon /> <span className="sort-indicator">{getSortIndicator('params')}</span>
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" title="Vocabulary size" onClick={() => toggleSort('vocab_size')}>
                    <VocabIcon /> <span className="sort-indicator">{getSortIndicator('vocab_size')}</span>
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {displayModels.length === 0 ? (
                <tr>
                  <td colSpan={5} className="loading">
                    {!provider ? 'Select a provider first' : isLoadingModels ? 'Loading...' : 'No results'}
                  </td>
                </tr>
              ) : (
                displayModels.map(m => {
                  const meta = modelMetas.get(m.value)
                  const params = m.num_parameters ?? meta?.num_parameters ?? null
                  return (
                    <tr
                      key={m.value}
                      className={m.value && modelName === m.value ? 'selected' : ''}
                      onClick={() => m.value && onModelChange(m.value)}
                    >
                      <td className="model-name">
                        {m.label}
                      </td>
                      <td className="model-indicators">
                        {m.value && cachedRepoIds.has(m.value) && (
                          <span className="cached-indicator" title="Cached on disk">
                            <CacheIcon />
                          </span>
                        )}
                        {meta != null && (
                          <span
                            className={`compat-indicator`}
                            title={meta.compatible ? 'Compatible' : meta.compat_warnings[0] || 'Incompatible'}
                          >
                            {meta.compatible ? <CheckIcon /> : <WarnIcon />}
                          </span>
                        )}
                      </td>
                      <td className="model-desc">
                        {m.downloads != null
                          ? m.downloads >= 1_000_000
                            ? `${(m.downloads / 1_000_000).toFixed(1)}M`
                            : m.downloads >= 1_000
                              ? `${(m.downloads / 1_000).toFixed(0)}K`
                              : m.downloads.toLocaleString()
                          : '—'}
                      </td>
                      <td className="model-storage">
                        {params != null
                          ? formatParamCount(params)
                          : meta === undefined
                            ? '…'
                            : '—'}
                      </td>
                      <td className="model-vocab">
                        {meta === undefined ? '…' : meta === null ? '—' : meta.vocab_size != null ? meta.vocab_size.toLocaleString() : '—'}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Client-side pagination */}
        <div className="pagination">
          <button
            type="button"
            onClick={() => setPage(p => Math.max(0, p - 1))}
            disabled={page === 0}
            className="pagination-btn"
          >
            ← Prev
          </button>
          <span className="pagination-info">
            {sortedFiltered.length > 0
              ? `${page * PAGE_SIZE + 1}–${Math.min((page + 1) * PAGE_SIZE, sortedFiltered.length)} of ${sortedFiltered.length}`
              : '—'}
          </span>
          <button
            type="button"
            onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
            disabled={page >= totalPages - 1}
            className="pagination-btn"
          >
            Next →
          </button>
        </div>

        {/* UMAP parameters */}
        <hr className="section-divider" />
        <div className="section-sublabel">UMAP Parameters</div>
        <div className="umap-params">
          <div className="umap-param-row">
            <label className="umap-param-label" htmlFor="umap-n-neighbors">
              n_neighbors
              <span className="umap-param-value">{umapParams.nNeighbors}</span>
            </label>
            <input
              id="umap-n-neighbors"
              type="range"
              min={5}
              max={100}
              step={1}
              value={umapParams.nNeighbors}
              onChange={(e) => setUmapParams({ nNeighbors: parseInt(e.target.value, 10) })}
              className="slider-input"
            />
            <div className="slider-range-labels"><span>5</span><span>100</span></div>
            <p className="hint">Local vs global structure balance</p>
          </div>
          <div className="umap-param-row">
            <label className="umap-param-label" htmlFor="umap-min-dist">
              min_dist
              <span className="umap-param-value">{umapParams.minDist.toFixed(2)}</span>
            </label>
            <input
              id="umap-min-dist"
              type="range"
              min={0.0}
              max={0.99}
              step={0.01}
              value={umapParams.minDist}
              onChange={(e) => setUmapParams({ minDist: parseFloat(e.target.value) })}
              className="slider-input"
            />
            <div className="slider-range-labels"><span>0.00</span><span>0.99</span></div>
            <p className="hint">Cluster compactness (low = tight)</p>
          </div>
          <button
            type="button"
            className="reset-btn"
            onClick={() => setUmapParams({ ...DEFAULT_UMAP_PARAMS })}
          >
            Reset to defaults
          </button>
        </div>

        {/* Load Vocabulary */}
        <button
          type="button"
          onClick={onLoadVocabulary}
          disabled={vocabularyLoading || loading || !modelName}
          className={vocabularyLoading ? 'loading' : ''}
        >
          {vocabularyLoading ? 'Loading...' : 'Load Vocabulary'}
        </button>
        <p className="hint">Load model and compute UMAP for 3D visualization</p>
      </section>

      <section className="control-section">
        <h3>Generate Trajectory</h3>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (trajectoryPrompt.trim()) onGenerateTrajectory(trajectoryPrompt.trim())
          }}
          className="generate-form"
        >
          <input
            type="text"
            value={trajectoryPrompt}
            onChange={(e) => setTrajectoryPrompt(e.target.value)}
            placeholder="Enter prompt..."
            disabled={isGeneratingTrajectory}
          />
          <button
            type="submit"
            disabled={loading || isGeneratingTrajectory || !trajectoryPrompt.trim()}
            className={isGeneratingTrajectory ? 'generating' : ''}
          >
            {isGeneratingTrajectory ? 'Generating...' : 'Generate Trajectory'}
          </button>
        </form>
        <TrajectoryTokenControls />
      </section>

      {/* Analysis section removed — UMAP and clustering are now handled automatically on vocabulary load */}
    </div>
  )
}
