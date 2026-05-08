import React, { useState, useEffect, useRef } from 'react'
import { Toaster, toast } from 'react-hot-toast'
import LatentSpaceViewer from './components/LatentSpaceViewer'
import ControlPanel from './components/ControlPanel'
import VisualizationControls from './components/VisualizationControls'
import TrajectorySidebar from './components/TrajectorySidebar'
import EmbeddingSidebar from './components/EmbeddingSidebar'
import { ValidationPanel } from './components/ValidationPanel'
import { ClusterSidebar } from './components/ClusterSidebar'
import { useStore } from './hooks/useStore'
import { useResizable } from './hooks/useResizable'
import { api, streamGenerate } from './services/api'
import './App.css'


function App() {
  const {
    addEmbedding,
    clearEmbeddings,
    embeddings,
    setEmbeddings,
    setClusters,
    modelProvider,
    setModelProvider,
    modelName,
    setModelName,
    trajectory,
    startGeneration,
    addTrajectoryStep,
    setGenerating,
    setVocabularyPositions,
    vocabularyLoading,
    setVocabularyLoading,
    setVocabularyError,
    loadingStatus,
    setLoadingStatus,
    selectedEmbedding,
    clusterResult,
    generationParams,
    umapParams,
  } = useStore()
  const [loading, setLoading] = useState(false)
  const [health, setHealth] = useState<{ status: string; model_loaded: boolean } | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  // Handle Load Vocabulary button click
  const handleLoadVocabulary = async () => {
    if (!modelName) {
      toast.error('Please select a model first')
      return
    }

    setVocabularyLoading(true)
    setVocabularyError(null)
    try {
      const positions = await api.getVocabularyPositions(
        modelProvider,
        modelName,
        umapParams.nNeighbors,
        umapParams.minDist,
      )
      setVocabularyPositions(positions)

      // Warn if a trajectory from a different model is already in the scene
      if (trajectory.steps.length > 0 && trajectory.modelName && trajectory.modelName !== positions.modelName) {
        toast(
          `Vocabulary is for ${positions.modelName}, but the current trajectory was generated with ${trajectory.modelName}. Trajectory positions are no longer aligned.`,
          { duration: 8000, id: 'vocab-mismatch' }
        )
      }

      toast.success(
        `Loaded ${positions.vocabSize.toLocaleString()} vocabulary tokens${positions.isCached ? ' (cached)' : ''}`,
        { id: 'vocabulary' }
      )
    } catch (error) {
      console.error('Failed to load vocabulary positions:', error)
      setVocabularyError(error instanceof Error ? error.message : 'Failed to load vocabulary')
      toast.error('Failed to load vocabulary', { id: 'vocabulary' })
    } finally {
      setVocabularyLoading(false)
    }
  }

  // SSE for real-time status updates (replaces polling)
  useEffect(() => {
    let cleanup: (() => void) | undefined
    
    const startStatusStream = () => {
      if (cleanup) cleanup()
      cleanup = api.streamStatus(
        (status) => {
          setLoadingStatus(status)
        },
        (error) => {
          console.error('Status stream error:', error)
          setTimeout(startStatusStream, 3000)
        }
      )
    }
    
    startStatusStream()
    
    return () => {
      if (cleanup) cleanup()
    }
  }, [setLoadingStatus])
  useEffect(() => {
    let mounted = true
    const checkHealth = async () => {
      try {
        const data = await api.health()
        if (mounted) setHealth(data)
      } catch (error) {
        console.error('Health check failed, retrying in 2s...', error)
        if (mounted) setTimeout(checkHealth, 2000)
      }
    }
    checkHealth()
    return () => { mounted = false }
  }, [])

  // NOTE: Vocabulary is now loaded on-demand via "Load Vocabulary" button
  // This prevents auto-loading models at startup which was causing OOM errors
  // Users must explicitly select a provider and click "Load Vocabulary" to begin

  const handleGenerate = async (prompt: string) => {
    setLoading(true)
    toast.loading('Generating embedding...', { id: 'generate' })
    try {
      const response = await api.embed(prompt, modelProvider)
      const positioned = response.position3d != null
      addEmbedding({
        id: Date.now(),
        position: response.position3d ?? null,
        label: prompt.substring(0, 30),
        text: prompt,
        vector: response.embedding,
        model: response.model,
        provider: response.provider,
      })
      toast.success(
        positioned ? 'Embedding generated!' : 'Embedding generated (no position — load vocabulary to place it in space)',
        { id: 'generate' }
      )
    } catch (error) {
      console.error('Failed to generate embedding:', error)
      toast.error('Failed to generate embedding', { id: 'generate' })
    } finally {
      setLoading(false)
    }
  }

  const handleGenerateBatch = async (prompts: string[]) => {
    setLoading(true)
    toast.loading(`Generating ${prompts.length} embeddings...`, { id: 'batch' })
    try {
      const response = await api.embedBatch(prompts, modelProvider)
      response.forEach((res, idx) => {
        addEmbedding({
          id: Date.now() + idx,
          position: res.position3d ?? null,
          label: prompts[idx].substring(0, 30),
          text: prompts[idx],
          vector: res.embedding,
          model: res.model,
          provider: res.provider,
        })
      })
      toast.success(`Generated ${response.length} embeddings!`, { id: 'batch' })
    } catch (error) {
      console.error('Failed to generate batch:', error)
      toast.error('Batch generation failed', { id: 'batch' })
    } finally {
      setLoading(false)
    }
  }

  const handleGenerateTrajectory = (prompt: string) => {
    // Cancel any existing generation
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    
    startGeneration(prompt, modelName)
    toast.loading('Generating trajectory...', { id: 'trajectory' })
    
    abortControllerRef.current = streamGenerate(
      {
        prompt,
        model_provider: modelProvider,
        max_tokens: generationParams.useCustomTokenLimit
          ? generationParams.trajectoryMaxTokens
          : generationParams.dynamicMaxCap,
        top_k: 10,
        stop_sequences: generationParams.stopSequences.length > 0
          ? generationParams.stopSequences
          : undefined,
        repetition_window: generationParams.enableRepetitionDetection
          ? generationParams.repetitionWindow
          : undefined,
      },
      (step) => {
        addTrajectoryStep(step)
      },
      (totalSteps) => {
        setGenerating(false)
        toast.success(`Generated ${totalSteps} tokens!`, { id: 'trajectory' })
        abortControllerRef.current = null
      },
      (error) => {
        setGenerating(false)
        toast.error(`Generation failed: ${error}`, { id: 'trajectory' })
        abortControllerRef.current = null
      }
    )
  }

  const handleReduceDimensions = async () => {
    if (embeddings.length === 0) return
    setLoading(true)
    toast.loading('Running UMAP...', { id: 'umap' })
    try {
      const vectors = embeddings.map(e => e.vector)
      const response = await api.reduce(vectors)
      setEmbeddings(embeddings.map((e, i) => ({
        ...e,
        position: response.coordinates[i] as [number, number, number],
      })))
      toast.success('UMAP complete!', { id: 'umap' })
    } catch (error) {
      console.error('UMAP failed:', error)
      toast.error('UMAP reduction failed', { id: 'umap' })
    } finally {
      setLoading(false)
    }
  }

  const handleCluster = async () => {
    if (embeddings.length === 0) return
    setLoading(true)
    toast.loading('Running HDBSCAN...', { id: 'cluster' })
    try {
      const vectors = embeddings.map(e => e.vector)
      const response = await api.cluster(vectors)
      setClusters(response.labels)
      toast.success(`Found ${response.num_clusters} clusters!`, { id: 'cluster' })
    } catch (error) {
      console.error('Clustering failed:', error)
      toast.error('Clustering failed', { id: 'cluster' })
    } finally {
      setLoading(false)
    }
  }

  // Compute status display
  const getStatusDisplay = () => {
    if (!health) {
      return { text: 'Connecting to backend...', isActive: false, showProgress: false, progress: null }
    }

    const { stage, message, detail, progress } = loadingStatus
    
    if (stage === 'ready') {
      return { text: 'Ready', isActive: true, showProgress: false, progress: null }
    }
    
    if (stage === 'idle') {
      // Backend is up but doing nothing background-intensive
      // If we know vocabulary is loading but status hasn't caught up:
      if (vocabularyLoading) {
        return { text: 'Initializing model...', isActive: false, showProgress: true, progress: null }
      }
      // If no model is loaded yet:
      if (!health.model_loaded) {
        return { text: 'Backend Ready (No Model)', isActive: true, showProgress: false, progress: null }
      }
      return { text: 'Ready', isActive: true, showProgress: false, progress: null }
    }
    
    if (stage === 'error') {
      return { text: `Error: ${loadingStatus.error}`, isActive: false, showProgress: false, progress: null }
    }
    
    // Active loading states
    let text = message
    if (detail) {
      text = detail
    }
    if (progress !== null) {
      text += ` (${Math.round(progress * 100)}%)`
    }
    
    return { text, isActive: false, showProgress: true, progress }
  }
  
  const statusDisplay = getStatusDisplay()

  const [leftSidebarOpen, setLeftSidebarOpen] = useState(true)
  const { width: leftWidth, sidebarRef: leftSidebarRef, handleMouseDown: leftResizeDown } = useResizable('ll-left-sidebar', 0.22, 'left')

  return (
    <div className="app">
      <Toaster position="top-right" />
      <header className="app-header">
        <h1>Latent Lens</h1>
        <div className="status">
          <span className={`status-dot ${statusDisplay.isActive ? 'active' : loadingStatus.stage === 'error' ? 'error' : 'loading'}`} />
          <span className="status-text">{statusDisplay.text}</span>
          {statusDisplay.showProgress && statusDisplay.progress !== null && (
            <div className="status-progress">
              <div
                className="status-progress-bar"
                style={{ width: `${Math.round((statusDisplay.progress ?? 0) * 100)}%` }}
              />
            </div>
          )}
        </div>
      </header>

      <main className="app-main">
        <aside
          ref={(el) => { leftSidebarRef.current = el }}
          className={`sidebar ${leftSidebarOpen ? '' : 'collapsed'}`}
          style={leftSidebarOpen ? { width: leftWidth, minWidth: leftWidth, transition: 'none' } : undefined}
        >
          <div className="sidebar-toggle">
            <button className="sidebar-toggle-btn" onClick={() => setLeftSidebarOpen(!leftSidebarOpen)}>
              {leftSidebarOpen ? '◂ Collapse' : '▸'}
            </button>
          </div>
          <div className="sidebar-content" style={{ display: leftSidebarOpen ? 'flex' : 'none' }}>
            <ControlPanel
              onGenerate={handleGenerate}
              onGenerateBatch={handleGenerateBatch}
              onGenerateTrajectory={handleGenerateTrajectory}
              onCluster={handleCluster}
              onReduce={handleReduceDimensions}
              onClearEmbeddings={clearEmbeddings}
              onLoadVocabulary={handleLoadVocabulary}
              embeddingCount={embeddings.length}
              loading={loading}
              isGeneratingTrajectory={trajectory.isGenerating}
              vocabularyLoading={vocabularyLoading}
              provider={modelProvider}
              modelName={modelName}
              onProviderChange={setModelProvider}
              onModelChange={setModelName}
            />
            <div className="sidebar-divider" />
            <ValidationPanel />
          </div>
          {leftSidebarOpen && (
            <div className="resize-handle resize-handle--right" onMouseDown={leftResizeDown} />
          )}
        </aside>

        <div
          className="viewer-container"
          style={{ '--sidebar-width': `${leftSidebarOpen ? leftWidth : 40}px` } as React.CSSProperties}
        >
          <LatentSpaceViewer />
          <VisualizationControls />
        </div>
        
        {clusterResult !== null && <ClusterSidebar />}
        {(trajectory.steps.length > 0 || trajectory.isGenerating) && <TrajectorySidebar />}
        {selectedEmbedding !== null && <EmbeddingSidebar />}
      </main>
    </div>
  )
}

export default App
