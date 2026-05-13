import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, act } from '@testing-library/react'
import { renderHook } from '@testing-library/react'
import { Step1_ModelLoad } from './Step1_ModelLoad'
import { useStore } from '../../hooks/useStore'

// ── Mocks ────────────────────────────────────────────────────────────────────

vi.mock('../ModelSelector', () => ({
  ModelSelector: ({ provider, modelName, onProviderChange, onModelChange }: any) => (
    <div data-testid="model-selector">
      <span data-testid="provider">{provider}</span>
      <span data-testid="model">{modelName}</span>
      <button data-testid="change-provider" onClick={() => onProviderChange('llama-cpp')}>Change Provider</button>
      <button data-testid="change-model" onClick={() => onModelChange('test-model')}>Change Model</button>
    </div>
  )
}))

vi.mock('../../services/api', () => ({
  api: { loadModel: vi.fn() }
}))

vi.mock('react-hot-toast', () => ({
  toast: { success: vi.fn(), error: vi.fn() }
}))

// Import mocked modules after vi.mock calls
import { api } from '../../services/api'
import { toast } from 'react-hot-toast'

const mockApi = api as unknown as { loadModel: ReturnType<typeof vi.fn> }
const mockToast = toast as unknown as { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn> }

// ── Store reset helper ───────────────────────────────────────────────────────

function resetStore() {
  const { result } = renderHook(() => useStore())
  act(() => {
    result.current.setModelProvider('huggingface')
    result.current.setModelName('')
    result.current.setPipelineStepStatus(0, 'pending')
    result.current.setPipelineStepStatus(1, 'pending')
    result.current.setPipelineStepStatus(2, 'pending')
    result.current.setPipelineStepStatus(3, 'pending')
    result.current.setPipelineStepConfig(0, {})
    result.current.setPipelineStepConfig(1, {})
    result.current.setPipelineStepConfig(2, {})
    result.current.setPipelineStepConfig(3, {})
    result.current.setPipelineCurrentStep(0)
  })
}

// ── Tests ────────────────────────────────────────────────────────────────────

describe('Step1_ModelLoad', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    resetStore()
  })

  it('renders Step 1 title', () => {
    render(<Step1_ModelLoad />)
    expect(screen.getByText('Step 1: Load Model')).toBeTruthy()
  })

  it('shows "Load Model" button when step is not complete', () => {
    render(<Step1_ModelLoad />)
    expect(screen.getByRole('button', { name: 'Load Model' })).toBeTruthy()
  })

  it('shows "Reload Model" button when step is complete', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineStepStatus(0, 'complete') })

    render(<Step1_ModelLoad />)
    expect(screen.getByRole('button', { name: 'Reload Model' })).toBeTruthy()
  })

  it('button is disabled when no model is selected', () => {
    render(<Step1_ModelLoad />)
    const button = screen.getByRole('button', { name: 'Load Model' })
    expect(button).toBeDisabled()
  })

  it('clicking Load Model calls api.loadModel with correct provider and model', async () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setModelProvider('huggingface')
      result.current.setModelName('bert-base-uncased')
    })

    mockApi.loadModel.mockResolvedValue({ status: 'ok', provider: 'huggingface', model: 'bert-base-uncased' })

    render(<Step1_ModelLoad />)
    const button = screen.getByRole('button', { name: 'Load Model' })
    expect(button).not.toBeDisabled()

    await act(async () => { button.click() })

    expect(mockApi.loadModel).toHaveBeenCalledWith('huggingface', 'bert-base-uncased')
  })

  it('on success, calls complete() and shows success toast', async () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setModelProvider('huggingface')
      result.current.setModelName('bert-base-uncased')
    })

    mockApi.loadModel.mockResolvedValue({ status: 'ok', provider: 'huggingface', model: 'bert-base-uncased' })

    render(<Step1_ModelLoad />)
    const button = screen.getByRole('button', { name: 'Load Model' })

    await act(async () => { button.click() })

    // Verify step is completed
    expect(result.current.pipeline.steps[0].status).toBe('complete')
    // Verify toast
    expect(mockToast.success).toHaveBeenCalledWith('Model bert-base-uncased loaded')
  })

  it('on error, calls fail() and shows error toast', async () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setModelProvider('huggingface')
      result.current.setModelName('bert-base-uncased')
    })

    mockApi.loadModel.mockRejectedValue(new Error('Model not found'))

    render(<Step1_ModelLoad />)
    const button = screen.getByRole('button', { name: 'Load Model' })

    await act(async () => { button.click() })

    // Verify step is failed
    expect(result.current.pipeline.steps[0].status).toBe('error')
    // Verify toast
    expect(mockToast.error).toHaveBeenCalledWith('Model not found')
  })

  it('shows error message when load fails', async () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setModelProvider('huggingface')
      result.current.setModelName('bert-base-uncased')
    })

    mockApi.loadModel.mockRejectedValue(new Error('Connection refused'))

    render(<Step1_ModelLoad />)
    const button = screen.getByRole('button', { name: 'Load Model' })

    await act(async () => { button.click() })

    expect(screen.getByText('Connection refused')).toBeTruthy()
  })
})
