import React, { useState, useEffect, useRef } from 'react'
import { Toaster, toast } from 'react-hot-toast'
import LatentSpaceViewer from './components/LatentSpaceViewer'
import ControlPanel from './components/ControlPanel'
import VisualizationControls from './components/VisualizationControls'
import TrajectorySidebar from './components/TrajectorySidebar'
import EmbeddingSidebar from './components/EmbeddingSidebar'
import { ClusterSidebar } from './components/ClusterSidebar'
import { useStore } from './hooks/useStore'
import { useResizable } from './hooks/useResizable'
import { api, streamGenerate } from './services/api'
import './App.css'


function App() {
  const {
    modelProvider,
    modelName,
    trajectory,
    startGeneration,
    addTrajectoryStep,
    setGenerating,
    loadingStatus,
    setLoadingStatus,
    statusStreamConnected,
    setStatusStreamConnected,
    selectedEmbedding,
    clusterResult,
    generationParams,
  } = useStore()
  const [health, setHealth] = useState<{ status: string; model_loaded: boolean } | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)
  const statusPollRef = useRef<number | null>(null)
  const streamRetryTimeoutRef = useRef<number | null>(null)
  const statusWatchdogRef = useRef<number | null>(null)
  const lastStatusAtRef = useRef<number>(Date.now())

  // Ensure any in-flight generation is aborted when the component unmounts
  // Rationale: leaving an active fetch/stream running after unmount can lead
  // to memory leaks or attempts to update state on an unmounted component.
  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        try {
          abortControllerRef.current.abort()
        } catch (e) {
          // ignore
        }
      }
    }
  }, [])

  // SSE for real-time status updates with polling fallback
  useEffect(() => {
    let cleanup: (() => void) | undefined
    let eventSourceRef: EventSource | null = null
    let unmounted = false

    const clearStatusPoll = () => {
      if (statusPollRef.current !== null) {
        window.clearInterval(statusPollRef.current)
        statusPollRef.current = null
      }
    }

    const clearStreamRetry = () => {
      if (streamRetryTimeoutRef.current !== null) {
        window.clearTimeout(streamRetryTimeoutRef.current)
        streamRetryTimeoutRef.current = null
      }
    }

    const clearStatusWatchdog = () => {
      if (statusWatchdogRef.current !== null) {
        window.clearInterval(statusWatchdogRef.current)
        statusWatchdogRef.current = null
      }
    }

    const updateStatus = (status: typeof loadingStatus) => {
      lastStatusAtRef.current = Date.now()
      setLoadingStatus(status)
      setStatusStreamConnected(true)
    }

    const startStatusPoll = () => {
      if (statusPollRef.current !== null) return
      statusPollRef.current = window.setInterval(async () => {
        try {
          const data = await api.getStatus()
          if (!unmounted) {
            updateStatus(data)
            api.health()
              .then(setHealth)
              .catch(() => setHealth(null))
          }
        } catch (error) {
          if (!unmounted) {
            setStatusStreamConnected(false)
          }
        }
      }, 10000)
    }

    const startStatusStream = () => {
      clearStreamRetry()
      if (cleanup) cleanup()
      const stream = api.streamStatus(
        (status) => {
          updateStatus(status)
        },
        (error) => {
          console.error('Status stream error:', error)
          setStatusStreamConnected(false)
          startStatusPoll()
          streamRetryTimeoutRef.current = window.setTimeout(() => {
            if (!unmounted) {
              startStatusStream()
            }
          }, 3000)
        },
        () => {
          setStatusStreamConnected(true)
          clearStatusPoll()
          api.getStatus()
            .then(updateStatus)
            .catch(() => setStatusStreamConnected(false))
          api.health()
            .then(setHealth)
            .catch(() => setHealth(null))
        }
      )
      cleanup = stream.cleanup
      eventSourceRef = stream.eventSource
    }

    startStatusStream()
    statusWatchdogRef.current = window.setInterval(() => {
      if (unmounted) return
      const elapsed = Date.now() - lastStatusAtRef.current
      if (elapsed > 30000 && eventSourceRef?.readyState !== EventSource.OPEN) {
        setStatusStreamConnected(false)
      }
    }, 5000)
    
    return () => {
      unmounted = true
      if (cleanup) cleanup()
      clearStatusPoll()
      clearStreamRetry()
      clearStatusWatchdog()
    }
  }, [setLoadingStatus, setStatusStreamConnected])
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
        temperature: generationParams.temperature,
        top_k: generationParams.topK,
        top_p: generationParams.topP,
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

  // Compute status display
  const getStatusDisplay = () => {
    if (!statusStreamConnected) {
      return { text: 'Backend disconnected - reconnecting...', isActive: false, showProgress: false, progress: null }
    }

    if (!health) {
      return { text: 'Connecting to backend...', isActive: false, showProgress: false, progress: null }
    }

    const { stage, message, progress } = loadingStatus

    const buildContextText = () => {
      const parts: string[] = []
      if (loadingStatus.vocabSize) parts.push(`${loadingStatus.vocabSize.toLocaleString()} tokens`)
      if (clusterResult) parts.push(`${clusterResult.nClusters} clusters`)
      if (trajectory.isGenerating) {
        parts.push(`generating… (${trajectory.steps.length})`)
      } else if (trajectory.steps.length > 0) {
        parts.push(`${trajectory.steps.length}-token trajectory`)
      }
      return parts.length > 0 ? parts.join(' · ') : 'Ready'
    }

    if (stage === 'ready') {
      return { text: buildContextText(), isActive: true, showProgress: false, progress: null }
    }

    if (stage === 'idle') {
      if (!health.model_loaded) {
        return { text: 'Backend Ready (No Model)', isActive: true, showProgress: false, progress: null }
      }
      return { text: buildContextText(), isActive: true, showProgress: false, progress: null }
    }

    if (stage === 'error') {
      return { text: `Error: ${loadingStatus.error}`, isActive: false, showProgress: false, progress: null }
    }

    // Active loading states — show clean label + animated indeterminate bar
    const STAGE_LABELS: Record<string, string> = {
      extracting_embeddings: 'Extracting token embeddings...',
    }
    const label = STAGE_LABELS[stage] || message
    const displayText = progress !== null
      ? `${label} (${Math.round(progress * 100)}%)`
      : label

    return { text: displayText, isActive: false, showProgress: true, progress }
  }
  
  const statusDisplay = getStatusDisplay()

  const [leftSidebarOpen, setLeftSidebarOpen] = useState(true)
  const { width: leftWidth, sidebarRef: leftSidebarRef, handleMouseDown: leftResizeDown } = useResizable('ll-left-sidebar', 0.22, 'left')

  return (
    <div className="app">
      <Toaster position="top-right" />
      <header className="app-header">
        <h1>VocabAtlas</h1>
        <div className="status">
          <span
            className={`status-dot ${!statusStreamConnected
              ? 'error'
              : statusDisplay.isActive
                ? 'active'
                : loadingStatus.stage === 'error'
                  ? 'error'
                  : 'loading'
            }`}
          />
          <span className="status-text">{statusDisplay.text}</span>
          {statusDisplay.showProgress && (
            <div className="status-progress">
              <div
                className={`status-progress-bar${statusDisplay.progress === null ? ' indeterminate' : ''}`}
                style={statusDisplay.progress !== null
                  ? { width: `${Math.round(statusDisplay.progress * 100)}%` }
                  : undefined}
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
              onGenerateTrajectory={handleGenerateTrajectory}
              isGeneratingTrajectory={trajectory.isGenerating}
            />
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
        
        <div className="right-panel">
          {clusterResult !== null && <ClusterSidebar />}
          {(trajectory.steps.length > 0 || trajectory.isGenerating) && <TrajectorySidebar />}
          {selectedEmbedding !== null && <EmbeddingSidebar />}
        </div>
      </main>
    </div>
  )
}

export default App
