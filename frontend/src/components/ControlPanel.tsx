import { useState, useEffect } from 'react'
import './ControlPanel.css'
import { useStore } from '../hooks/useStore'
import { PipelineWizard } from './pipeline/PipelineWizard'
import { Slider } from './Slider'

interface ControlPanelProps {
  onGenerateTrajectory: (prompt: string) => void
  loading: boolean
  isGeneratingTrajectory: boolean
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
        <Slider
          min={1}
          max={500}
          step={1}
          value={generationParams.trajectoryMaxTokens}
          onChange={setTrajectoryMaxTokens}
          label="Max Tokens"
        />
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
        <Slider
          min={0.0}
          max={2.0}
          step={0.1}
          value={generationParams.temperature}
          onChange={setTemperature}
          label="Temperature"
          hint="0 = greedy, 2 = chaotic"
          formatValue={(v) => v.toFixed(1)}
        />
        <Slider
          min={1}
          max={100}
          step={1}
          value={generationParams.topK}
          onChange={setTopK}
          label="Top-k"
          hint="Number of candidate tokens"
        />
        <Slider
          min={0.01}
          max={1.0}
          step={0.01}
          value={generationParams.topP}
          onChange={setTopP}
          label="Top-p"
          hint="Nucleus cutoff"
          formatValue={(v) => v.toFixed(2)}
        />
      </div>
    </div>
  )
}

export default function ControlPanel({
  onGenerateTrajectory,
  loading,
  isGeneratingTrajectory,
}: ControlPanelProps) {
  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')

  return (
    <div className="control-panel">
      <section className="control-section">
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
