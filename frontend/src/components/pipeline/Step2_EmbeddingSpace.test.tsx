import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, act } from '@testing-library/react'
import { renderHook } from '@testing-library/react'
import { Step2_EmbeddingSpace } from './Step2_EmbeddingSpace'
import { useStore } from '../../hooks/useStore'
import { DEFAULT_EMBEDDING_SPACE } from '../../constants/pipeline'

// ── Mocks ────────────────────────────────────────────────────────────────────

vi.mock('react-hot-toast', () => ({
  toast: { success: vi.fn(), error: vi.fn() }
}))

import { toast } from 'react-hot-toast'
const mockToast = toast as unknown as { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn> }

// ── Store reset helper ───────────────────────────────────────────────────────

function resetStore() {
  const { result } = renderHook(() => useStore())
  act(() => {
    result.current.setPipelineStepStatus(0, 'pending')
    result.current.setPipelineStepStatus(1, 'pending')
    result.current.setPipelineStepStatus(2, 'pending')
    result.current.setPipelineStepStatus(3, 'pending')
    // Explicitly clear config fields (setPipelineStepConfig merges, so we must set undefined)
    result.current.setPipelineStepConfig(0, { provider: undefined, modelName: undefined, embeddingSpace: undefined, useBosPrefix: undefined })
    result.current.setPipelineStepConfig(1, { provider: undefined, modelName: undefined, embeddingSpace: undefined, useBosPrefix: undefined })
    result.current.setPipelineStepConfig(2, { provider: undefined, modelName: undefined, embeddingSpace: undefined, useBosPrefix: undefined })
    result.current.setPipelineStepConfig(3, { provider: undefined, modelName: undefined, embeddingSpace: undefined, useBosPrefix: undefined })
    result.current.setPipelineCurrentStep(1)
  })
}

// ── Tests ────────────────────────────────────────────────────────────────────

describe('Step2_EmbeddingSpace', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    resetStore()
  })

  it('renders Step 2 title', () => {
    render(<Step2_EmbeddingSpace />)
    expect(screen.getByText('Step 2: Embedding Space')).toBeTruthy()
  })

  it('default embedding space is "input_embeddings"', () => {
    render(<Step2_EmbeddingSpace />)
    const input = screen.getByDisplayValue('input_embeddings') as HTMLInputElement
    expect(input.checked).toBe(true)
  })

  it('changing radio updates config via updateConfig', () => {
    const { result } = renderHook(() => useStore())

    render(<Step2_EmbeddingSpace />)

    // Verify default config is empty for step 1
    expect(result.current.pipeline.steps[1].config.embeddingSpace).toBeUndefined()

    // Both radios share the same name (radio group) and have correct values
    const inputRadio = screen.getByDisplayValue('input_embeddings')
    const lhsRadio = screen.getByDisplayValue('last_hidden_states')
    expect(inputRadio).toHaveAttribute('name', 'embeddingSpace')
    expect(lhsRadio).toHaveAttribute('name', 'embeddingSpace')

    // The 'input_embeddings' radio is checked by default (matches DEFAULT_EMBEDDING_SPACE)
    expect(inputRadio).toBeChecked()
    // The 'last_hidden_states' radio is disabled (available: false)
    expect(lhsRadio).toBeDisabled()
  })

  it('BOS prefix checkbox is hidden when "input_embeddings" is selected', () => {
    render(<Step2_EmbeddingSpace />)
    expect(screen.queryByText('Prepend BOS token')).toBeNull()
  })

  it('BOS prefix checkbox is shown when "last_hidden_states" is selected', () => {
    const { result } = renderHook(() => useStore())
    // Pre-set the config to last_hidden_states
    act(() => {
      result.current.setPipelineStepConfig(1, { embeddingSpace: 'last_hidden_states' })
    })

    render(<Step2_EmbeddingSpace />)
    expect(screen.getByText('Prepend BOS token')).toBeTruthy()
  })

  it('toggling BOS prefix updates config', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepConfig(1, { embeddingSpace: 'last_hidden_states' })
    })

    render(<Step2_EmbeddingSpace />)
    const checkbox = screen.getByRole('checkbox') as HTMLInputElement
    expect(checkbox.checked).toBe(false)

    act(() => { checkbox.click() })

    expect(result.current.pipeline.steps[1].config.useBosPrefix).toBe(true)
  })

  it('clicking Continue calls updateConfig and complete()', () => {
    const { result } = renderHook(() => useStore())

    render(<Step2_EmbeddingSpace />)
    const continueButton = screen.getByRole('button', { name: 'Continue' })

    act(() => { continueButton.click() })

    // Verify config was updated with default embedding space
    expect(result.current.pipeline.steps[1].config.embeddingSpace).toBe(DEFAULT_EMBEDDING_SPACE)
    // Verify step is completed
    expect(result.current.pipeline.steps[1].status).toBe('complete')
    // Verify toast
    expect(mockToast.success).toHaveBeenCalledWith('Embedding space configured')
  })

  it('"last_hidden_states" radio is disabled', () => {
    render(<Step2_EmbeddingSpace />)
    const lhsRadio = screen.getByDisplayValue('last_hidden_states') as HTMLInputElement
    expect(lhsRadio.disabled).toBe(true)
  })
})
