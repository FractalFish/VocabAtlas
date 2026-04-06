import { useState, useEffect, useRef } from 'react'
import { Toaster, toast } from 'react-hot-toast'
import LatentSpaceViewer from './components/LatentSpaceViewer'
import ControlPanel from './components/ControlPanel'
import VisualizationControls from './components/VisualizationControls'
import SelectionDetails from './components/SelectionDetails'
import TrajectorySidebar from './components/TrajectorySidebar'
import { useStore } from './hooks/useStore'
import { api, streamGenerate } from './services/api'
import './App.css'

function App() {
  const { 
    embeddings, 
    addEmbedding, 
    setEmbeddings,
    setClusters,
    modelProvider,
    setModelProvider,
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
  } = useStore()
  const [loading, setLoading] = useState(false)
  const [health, setHealth] = useState<{ status: string; model_loaded: boolean } | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  // SSE for real-time status updates (replaces polling)
  useEffect(() => {
    let cleanup: (() => void) | undefined
    
    const startStatusStream = () => {
      cleanup = api.streamStatus(
        (status) => {
          setLoadingStatus(status)
        },
        (error) => {
          console.error('Status stream error:', error)
          // Retry after delay on connection error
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

  // Load vocabulary positions on startup (triggers model load if needed)
  useEffect(() => {
    // Only require health check to pass, not model_loaded
    // The vocabulary endpoint will load the model if needed
    if (!health) return
    
    const loadVocabularyOnStartup = async () => {
      setVocabularyLoading(true)
      setVocabularyError(null)
      try {
        const positions = await api.getVocabularyPositions(modelProvider)
        setVocabularyPositions(positions)
        toast.success(
          `Loaded ${positions.vocabSize.toLocaleString()} vocabulary tokens${positions.isCached ? ' (cached)' : ''}`,
          { id: 'vocabulary' }
        )
      } catch (error) {
        console.error('Failed to load vocabulary positions:', error)
        setVocabularyError(error instanceof Error ? error.message : 'Failed to load vocabulary')
        // Don't show error toast - vocabulary is optional background feature
      } finally {
        setVocabularyLoading(false)
      }
    }
    
    loadVocabularyOnStartup()
  }, [health, modelProvider, setVocabularyPositions, setVocabularyLoading, setVocabularyError])

  const handleGenerate = async (prompt: string) => {
    setLoading(true)
    toast.loading('Generating embedding...', { id: 'generate' })
    try {
      const response = await api.embed(prompt, modelProvider)
      addEmbedding({
        id: Date.now(),
        position: [0, 0, 0],
        label: prompt.substring(0, 30),
        text: prompt,
        vector: response.embedding
      })
      toast.success('Embedding generated!', { id: 'generate' })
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
          position: [0, 0, 0],
          label: prompts[idx].substring(0, 30),
          text: prompts[idx],
          vector: res.embedding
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

  const handleCluster = async () => {
    if (embeddings.length === 0) return
    setLoading(true)
    toast.loading('Clustering...', { id: 'cluster' })
    try {
      const vectors = embeddings.map(e => e.vector)
      const response = await api.cluster(vectors)
      setClusters(response.labels)
      toast.success(`Found ${response.num_clusters} clusters`, { id: 'cluster' })
    } catch (error) {
      console.error('Failed to cluster:', error)
      toast.error('Clustering failed', { id: 'cluster' })
    } finally {
      setLoading(false)
    }
  }

  const handleReduceDimensions = async () => {
    if (embeddings.length === 0) return
    setLoading(true)
    toast.loading('Reducing dimensions...', { id: 'reduce' })
    try {
      const vectors = embeddings.map(e => e.vector)
      const response = await api.reduce(vectors)
      
      // Use functional update to work with latest state and guard against length mismatches
      setEmbeddings(prevEmbeddings => {
        if (!response.coordinates || response.coordinates.length !== prevEmbeddings.length) {
          console.warn(
            'Dimensionality reduction response mismatch: expected',
            prevEmbeddings.length,
            'coordinates but received',
            response.coordinates ? response.coordinates.length : 0
          )
          return prevEmbeddings
        }
        return prevEmbeddings.map((e, i) => ({
          ...e,
          position: response.coordinates[i] as [number, number, number]
        }))
      })
      
      toast.success('Dimensions reduced!', { id: 'reduce' })
    } catch (error) {
      console.error('Failed to reduce dimensions:', error)
      toast.error('Dimensionality reduction failed', { id: 'reduce' })
    } finally {
      setLoading(false)
    }
  }

  const handleGenerateTrajectory = (prompt: string) => {
    // Cancel any existing generation
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    
    startGeneration(prompt)
    toast.loading('Generating trajectory...', { id: 'trajectory' })
    
    abortControllerRef.current = streamGenerate(
      { prompt, model_provider: modelProvider, max_tokens: 30, top_k: 10 },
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
        <aside className={`sidebar ${leftSidebarOpen ? '' : 'collapsed'}`}>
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
              loading={loading}
              isGeneratingTrajectory={trajectory.isGenerating}
              provider={modelProvider}
              onProviderChange={setModelProvider}
            />
            <SelectionDetails />
            <VisualizationControls />
          </div>
        </aside>
        
        <div className="viewer-container">
          <LatentSpaceViewer />
        </div>
        
        {trajectory.steps.length > 0 || trajectory.isGenerating ? (
          <TrajectorySidebar />
        ) : null}
      </main>
    </div>
  )
}

export default App
