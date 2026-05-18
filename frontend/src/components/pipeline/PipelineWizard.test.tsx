import { describe, it, expect, beforeEach, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { renderHook, act } from '@testing-library/react'
import { useStore } from '../../hooks/useStore'

// Mock step components to avoid complex dependency chains
vi.mock('./Step1_ModelLoad', () => ({ Step1_ModelLoad: () => <div data-testid="step1">Step1</div> }))
vi.mock('./Step2_EmbeddingSpace', () => ({ Step2_EmbeddingSpace: () => <div data-testid="step2">Step2</div> }))
vi.mock('./Step3_Projection', () => ({
  Step3_Projection: () => <div data-testid="step3">Step3</div>,
  default: () => <div data-testid="step3">Step3</div>,
}))
vi.mock('./Step4_Clustering', () => ({
  Step4_Clustering: () => <div data-testid="step4">Step4</div>,
  default: () => <div data-testid="step4">Step4</div>,
}))

import { PipelineWizard } from './PipelineWizard'

describe('PipelineWizard', () => {
  beforeEach(() => {
    // Reset store to initial state before each test
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineCurrentStep(0)
      result.current.setPipelineStepStatus(0, 'pending')
      result.current.setPipelineStepStatus(1, 'pending')
      result.current.setPipelineStepStatus(2, 'pending')
      result.current.setPipelineStepStatus(3, 'pending')
    })
  })

  // ── Rendering step indicators ─────────────────────────────────────────────

  it('renders all 4 step indicators with titles and descriptions', () => {
    render(<PipelineWizard />)

    expect(screen.getByText('Model')).toBeInTheDocument()
    expect(screen.getByText('Load model weights')).toBeInTheDocument()

    expect(screen.getByText('Embeddings')).toBeInTheDocument()
    expect(screen.getByText('Extract vocabulary embeddings')).toBeInTheDocument()

    expect(screen.getByText('Projection')).toBeInTheDocument()
    expect(screen.getByText('Dimensionality reduction')).toBeInTheDocument()

    expect(screen.getByText('Clusters')).toBeInTheDocument()
    expect(screen.getByText('HDBSCAN clustering')).toBeInTheDocument()

    // All 4 step indicator buttons exist
    const buttons = screen.getAllByRole('button')
    expect(buttons).toHaveLength(4)
  })

  // ── Active step content rendering ─────────────────────────────────────────

  it('renders Step1_ModelLoad when currentStep is 0', () => {
    render(<PipelineWizard />)
    expect(screen.getByTestId('step1')).toBeInTheDocument()
  })

  it('renders Step2_EmbeddingSpace when currentStep is 1', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineCurrentStep(1) })

    render(<PipelineWizard />)
    expect(screen.getByTestId('step2')).toBeInTheDocument()
    expect(screen.queryByTestId('step1')).not.toBeInTheDocument()
  })

  it('renders Step3_Projection when currentStep is 2', async () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineCurrentStep(2) })

    render(<PipelineWizard />)
    expect(await screen.findByTestId('step3')).toBeInTheDocument()
    expect(screen.queryByTestId('step1')).not.toBeInTheDocument()
  })

  it('renders Step4_Clustering when currentStep is 3', async () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineCurrentStep(3) })

    render(<PipelineWizard />)
    expect(await screen.findByTestId('step4')).toBeInTheDocument()
    expect(screen.queryByTestId('step1')).not.toBeInTheDocument()
  })

  // ── Step navigation ───────────────────────────────────────────────────────

  it('clicking a step indicator navigates to that step if previous step is complete', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepStatus(0, 'complete')
      result.current.setPipelineStepStatus(1, 'pending')
      result.current.setPipelineCurrentStep(0)
    })

    render(<PipelineWizard />)

    const buttons = screen.getAllByRole('button')
    fireEvent.click(buttons[1]) // Click step 1 indicator

    expect(result.current.pipeline.currentStep).toBe(1)
  })

  it('clicking a step indicator does NOT navigate if previous step is not complete', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepStatus(0, 'pending')
      result.current.setPipelineCurrentStep(0)
    })

    render(<PipelineWizard />)

    const buttons = screen.getAllByRole('button')
    fireEvent.click(buttons[1]) // Click step 1 indicator

    expect(result.current.pipeline.currentStep).toBe(0)
  })

  it('step 0 is always clickable even if incomplete', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineCurrentStep(1)
      result.current.setPipelineStepStatus(0, 'pending')
    })

    render(<PipelineWizard />)

    const buttons = screen.getAllByRole('button')
    fireEvent.click(buttons[0]) // Click step 0 indicator

    expect(result.current.pipeline.currentStep).toBe(0)
  })

  // ── CSS class assignments ─────────────────────────────────────────────────

  it('current step indicator has "active" class', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineCurrentStep(2) })

    render(<PipelineWizard />)

    const buttons = screen.getAllByRole('button')
    expect(buttons[2]).toHaveClass('active')
    expect(buttons[0]).not.toHaveClass('active')
    expect(buttons[1]).not.toHaveClass('active')
    expect(buttons[3]).not.toHaveClass('active')
  })

  it('completed step indicator has "complete" class', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepStatus(0, 'complete')
      result.current.setPipelineStepStatus(1, 'complete')
      result.current.setPipelineStepStatus(2, 'pending')
      result.current.setPipelineStepStatus(3, 'pending')
    })

    render(<PipelineWizard />)

    const buttons = screen.getAllByRole('button')
    expect(buttons[0]).toHaveClass('complete')
    expect(buttons[1]).toHaveClass('complete')
    expect(buttons[2]).not.toHaveClass('complete')
    expect(buttons[3]).not.toHaveClass('complete')
  })

  it('step connector has "complete" class when previous step is complete', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepStatus(0, 'complete')
      result.current.setPipelineStepStatus(1, 'pending')
      result.current.setPipelineStepStatus(2, 'pending')
    })

    render(<PipelineWizard />)

    // There are 3 connectors (between 4 steps)
    const connectors = document.querySelectorAll('.step-connector')
    expect(connectors).toHaveLength(3)

    // Connector after step 0 should be 'complete' (step 0 is complete)
    expect(connectors[0]).toHaveClass('complete')

    // Connector after step 1 should NOT be 'complete' (step 1 is pending)
    expect(connectors[1]).not.toHaveClass('complete')

    // Connector after step 2 should NOT be 'complete' (step 2 is pending)
    expect(connectors[2]).not.toHaveClass('complete')
  })
})
