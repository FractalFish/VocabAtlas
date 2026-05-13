import { useState, useEffect } from 'react'
import './ControlPanel.css'
import { useStore } from '../hooks/useStore'
import { PipelineWizard } from './pipeline/PipelineWizard'
import { ModelSelector } from './ModelSelector'

interface ControlPanelProps {
  onGenerateTrajectory: (prompt: string) => void
  loading: boolean
  isGeneratingTrajectory: boolean
  provider: string
  modelName: string
  onProviderChange: (provider: string) => void
  onModelChange: (model: string) => void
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
  loading,
  isGeneratingTrajectory,
  provider,
  modelName,
  onProviderChange,
  onModelChange,
}: ControlPanelProps) {
  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3>Model</h3>

        <ModelSelector
          provider={provider}
          modelName={modelName}
          onProviderChange={onProviderChange}
          onModelChange={onModelChange}
        />

        {/* Pipeline Wizard — replaces monolithic Load Vocabulary */}
        <hr className="section-divider" />
        <PipelineWizard />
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
