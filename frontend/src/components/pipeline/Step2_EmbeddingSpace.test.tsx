import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, act, waitFor, fireEvent } from '@testing-library/react'
import { renderHook } from '@testing-library/react'
import { Step2_EmbeddingSpace } from './Step2_EmbeddingSpace'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import type { EmbeddingSpaceMeta } from '../../types'

// ── Mocks ────────────────────────────────────────────────────────────────────

vi.mock('react-hot-toast', () => ({
  toast: { success: vi.fn(), error: vi.fn() }
}))

vi.mock('../../services/api', () => ({
  api: { getEmbeddingSpaces: vi.fn() }
}))

import { toast } from 'react-hot-toast'
const mockToast = toast as unknown as { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn> }

const MOCK_SPACES: EmbeddingSpaceMeta[] = [
  { key: 'input_embeddings', label: 'Input Embeddings', description: 'Token embedding matrix — fast, no forward pass.', available: true, requiresForwardPass: false },
  { key: 'last_hidden_states', label: 'Last Hidden States', description: 'Requires batched forward passes — slower.', available: true, requiresForwardPass: true },
]

// ── Store reset helper ───────────────────────────────────────────────────────

function resetStore() {
  const { result } = renderHook(() => useStore())
  act(() => {
    result.current.setPipelineStepStatus(0, 'pending')
    result.current.setPipelineStepStatus(1, 'pending')
    result.current.setPipelineStepConfig(1, { embeddingSpace: undefined, useBosPrefix: undefined })
    result.current.setPipelineCurrentStep(1)
  })
}

// ── Tests ────────────────────────────────────────────────────────────────────

describe('Step2_EmbeddingSpace', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.getEmbeddingSpaces).mockResolvedValue(MOCK_SPACES)
    resetStore()
  })

  it('renders Step 2 title', () => {
    render(<Step2_EmbeddingSpace />)
    expect(screen.getByText('Step 2: Embedding Space')).toBeTruthy()
  })

  it('shows loading placeholder while fetching', () => {
    vi.mocked(api.getEmbeddingSpaces).mockReturnValue(new Promise(() => {}))
    render(<Step2_EmbeddingSpace />)
    const select = screen.getByRole('combobox')
    expect(select).toBeDisabled()
  })

  it('shows fetch error when API fails', async () => {
    vi.mocked(api.getEmbeddingSpaces).mockRejectedValue(new Error('Network error'))
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      expect(screen.getByText('Failed to load embedding spaces')).toBeTruthy()
    })
  })

  it('renders embedding space options from API', async () => {
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'Input Embeddings' })).toBeTruthy()
      expect(screen.getByRole('option', { name: 'Last Hidden States — requires forward pass' })).toBeTruthy()
    })
  })

  it('default selected is "input_embeddings"', async () => {
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      const select = screen.getByRole('combobox') as HTMLSelectElement
      expect(select.value).toBe('input_embeddings')
    })
  })

  it('shows description hint for selected space', async () => {
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      expect(screen.getByText('Token embedding matrix — fast, no forward pass.')).toBeTruthy()
    })
  })

  it('BOS prefix checkbox is hidden when "input_embeddings" is selected', async () => {
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      expect(screen.queryByText('Prepend BOS token')).toBeNull()
    })
  })

  it('BOS prefix checkbox appears when "last_hidden_states" is selected', async () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepConfig(1, { embeddingSpace: 'last_hidden_states' })
    })
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => {
      expect(screen.getByText('Prepend BOS token')).toBeTruthy()
    })
  })

  it('clicking Continue saves config and completes step', async () => {
    const { result } = renderHook(() => useStore())
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => screen.getByRole('combobox'))

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))

    expect(result.current.pipeline.steps[1].config.embeddingSpace).toBe('input_embeddings')
    expect(result.current.pipeline.steps[1].status).toBe('complete')
    expect(mockToast.success).toHaveBeenCalledWith('Embedding space configured')
  })

  it('changing select updates config', async () => {
    const { result } = renderHook(() => useStore())
    render(<Step2_EmbeddingSpace />)
    await waitFor(() => screen.getByRole('combobox'))

    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'last_hidden_states' } })

    expect(result.current.pipeline.steps[1].config.embeddingSpace).toBe('last_hidden_states')
  })
})
