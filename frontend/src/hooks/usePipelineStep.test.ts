import { describe, it, expect, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useStore } from './useStore'
import { usePipelineStep } from './usePipelineStep'

describe('usePipelineStep', () => {
  beforeEach(() => {
    // Reset store state before each test
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.clearEmbeddings()
      result.current.clearTrajectory()
      result.current.setLODConfig(null as never)
      result.current.setCameraDistance(5)
      result.current.setGenerating(false)
      result.current.setHoveredVocabTokenId(null)
      result.current.setClusterResult(null)
      result.current.setAnnotationResult(null)
      result.current.setValidationResult(null)
      result.current.setSelectedClusterIds([])
      result.current.setSelectedVocabTokenIds([])
      result.current.setCameraFocusTarget(null)
      result.current.setCameraFocusBounds(null)
      result.current.setSelectedStepIndices([])
      result.current.setSelectedAltTokenPairs([])
      // Reset pipeline state to initial
      result.current.setPipelineCurrentStep(0)
      result.current.invalidatePipelineSteps(0)
    })
  })

  it('returns correct initial config and status for step 0', () => {
    const { result } = renderHook(() => usePipelineStep(0))

    expect(result.current.config).toEqual({})
    expect(result.current.status).toBe('pending')
  })

  it('returns correct initial config and status for step 1', () => {
    const { result } = renderHook(() => usePipelineStep(1))

    expect(result.current.config).toEqual({})
    expect(result.current.status).toBe('pending')
  })

  it('returns correct initial config and status for step 2', () => {
    const { result } = renderHook(() => usePipelineStep(2))

    expect(result.current.config).toEqual({})
    expect(result.current.status).toBe('pending')
  })

  it('returns correct initial config and status for step 3', () => {
    const { result } = renderHook(() => usePipelineStep(3))

    expect(result.current.config).toEqual({})
    expect(result.current.status).toBe('pending')
  })

  it('updateConfig merges partial config into the step persistent config', () => {
    const { result } = renderHook(() => usePipelineStep(0))

    act(() => {
      result.current.updateConfig({ provider: 'huggingface' })
    })

    expect(result.current.config.provider).toBe('huggingface')

    act(() => {
      result.current.updateConfig({ modelName: 'bert-base' })
    })

    expect(result.current.config.provider).toBe('huggingface')
    expect(result.current.config.modelName).toBe('bert-base')
  })

  it('config reflects previously set values via setPipelineStepConfig', () => {
    const store = renderHook(() => useStore())
    act(() => {
      store.result.current.setPipelineStepConfig(2, { projectionMethod: 'umap' })
    })

    const { result } = renderHook(() => usePipelineStep(2))

    expect(result.current.config.projectionMethod).toBe('umap')
  })

  it('activate sets status to active', () => {
    const { result } = renderHook(() => usePipelineStep(0))

    expect(result.current.status).toBe('pending')

    act(() => {
      result.current.activate()
    })

    expect(result.current.status).toBe('active')
  })

  it('complete sets status to complete and advances currentStep', () => {
    const { result } = renderHook(() => usePipelineStep(0))
    const store = renderHook(() => useStore())

    act(() => {
      result.current.complete()
    })

    expect(result.current.status).toBe('complete')
    expect(store.result.current.pipeline.currentStep).toBe(1)
  })

  it('complete advances currentStep correctly for step 1', () => {
    const store = renderHook(() => useStore())
    act(() => {
      store.result.current.setPipelineCurrentStep(1)
    })

    const { result } = renderHook(() => usePipelineStep(1))

    act(() => {
      result.current.complete()
    })

    expect(result.current.status).toBe('complete')
    expect(store.result.current.pipeline.currentStep).toBe(2)
  })

  it('complete advances currentStep correctly for step 2', () => {
    const store = renderHook(() => useStore())
    act(() => {
      store.result.current.setPipelineCurrentStep(2)
    })

    const { result } = renderHook(() => usePipelineStep(2))

    act(() => {
      result.current.complete()
    })

    expect(result.current.status).toBe('complete')
    expect(store.result.current.pipeline.currentStep).toBe(3)
  })

  it('complete does not advance currentStep past last step', () => {
    const store = renderHook(() => useStore())
    act(() => {
      store.result.current.setPipelineCurrentStep(3)
    })

    const { result } = renderHook(() => usePipelineStep(3))

    act(() => {
      result.current.complete()
    })

    expect(result.current.status).toBe('complete')
    expect(store.result.current.pipeline.currentStep).toBe(3)
  })

  it('fail sets status to error', () => {
    const { result } = renderHook(() => usePipelineStep(0))

    expect(result.current.status).toBe('pending')

    act(() => {
      result.current.fail()
    })

    expect(result.current.status).toBe('error')
  })

  it('fail sets status to error for step 3', () => {
    const { result } = renderHook(() => usePipelineStep(3))

    act(() => {
      result.current.fail()
    })

    expect(result.current.status).toBe('error')
  })
})
