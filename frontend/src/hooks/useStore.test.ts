import { describe, it, expect, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useStore } from './useStore'
import type { Embedding, LODConfig, TrajectoryStep } from '../types'

describe('useStore', () => {
  beforeEach(() => {
    // Reset store state before each test
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.clearEmbeddings()
      result.current.clearTrajectory()
      result.current.setLODConfig(null as unknown as LODConfig)
      result.current.setCameraDistance(5)
      result.current.setGenerating(false)
    })
  })

  it('should have correct initial state', () => {
    const { result } = renderHook(() => useStore())
    
    expect(result.current.embeddings).toEqual([])
    expect(result.current.clusters).toEqual([])
    expect(result.current.modelProvider).toBe('huggingface')
    expect(result.current.selectedEmbedding).toBeNull()
    expect(result.current.lodConfig).toBeNull()
    expect(result.current.cameraDistance).toBe(5)
    expect(result.current.trajectory).toEqual({
      steps: [],
      isGenerating: false,
      currentStep: -1,
      prompt: '',
    })
  })

  it('should update embeddings with setEmbeddings', () => {
    const { result } = renderHook(() => useStore())
    const mockEmbeddings: Embedding[] = [
      { id: 1, position: [0, 0, 0], label: 'test', text: 'test', vector: [0.1, 0.2] }
    ]

    act(() => {
      result.current.setEmbeddings(mockEmbeddings)
    })

    expect(result.current.embeddings).toEqual(mockEmbeddings)
  })

  it('should add an embedding with addEmbedding', () => {
    const { result } = renderHook(() => useStore())
    const mockEmbedding: Embedding = { 
      id: 1, position: [0, 0, 0], label: 'test', text: 'test', vector: [0.1, 0.2] 
    }

    act(() => {
      result.current.addEmbedding(mockEmbedding)
    })

    expect(result.current.embeddings).toHaveLength(1)
    expect(result.current.embeddings[0]).toEqual(mockEmbedding)
  })

  it('should remove an embedding by id with removeEmbedding', () => {
    const { result } = renderHook(() => useStore())
    const mockEmbedding1: Embedding = { id: 1, position: [0, 0, 0], label: 'test1', text: 'test1', vector: [0.1] }
    const mockEmbedding2: Embedding = { id: 2, position: [1, 1, 1], label: 'test2', text: 'test2', vector: [0.2] }

    act(() => {
      result.current.setEmbeddings([mockEmbedding1, mockEmbedding2])
    })
    
    expect(result.current.embeddings).toHaveLength(2)

    act(() => {
      result.current.removeEmbedding(1)
    })

    expect(result.current.embeddings).toHaveLength(1)
    expect(result.current.embeddings[0]).toEqual(mockEmbedding2)
  })

  it('should reset embeddings and clusters with clearEmbeddings', () => {
    const { result } = renderHook(() => useStore())
    const mockEmbedding: Embedding = { id: 1, position: [0, 0, 0], label: 'test', text: 'test', vector: [0.1] }

    act(() => {
      result.current.setEmbeddings([mockEmbedding])
      result.current.setClusters([0])
    })

    expect(result.current.embeddings).toHaveLength(1)
    expect(result.current.clusters).toHaveLength(1)

    act(() => {
      result.current.clearEmbeddings()
    })

    expect(result.current.embeddings).toEqual([])
    expect(result.current.clusters).toEqual([])
  })

  it('should update LOD config with setLODConfig', () => {
    const { result } = renderHook(() => useStore())
    const mockLODConfig: LODConfig = {
      distances: [0, 10, 25, 50],
      levels: [],
      maxPoints: 1000,
      adaptiveQuality: true
    }

    act(() => {
      result.current.setLODConfig(mockLODConfig)
    })

    expect(result.current.lodConfig).toEqual(mockLODConfig)
  })

  it('should update camera distance with setCameraDistance', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.setCameraDistance(15)
    })

    expect(result.current.cameraDistance).toBe(15)
  })

  it('should initialize trajectory state with startGeneration', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.startGeneration('test prompt')
    })

    expect(result.current.trajectory).toEqual({
      steps: [],
      isGenerating: true,
      currentStep: -1,
      prompt: 'test prompt'
    })
  })

  it('should append step and update currentStep with addTrajectoryStep', () => {
    const { result } = renderHook(() => useStore())
    const mockStep: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0]
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(mockStep)
    })

    expect(result.current.trajectory.steps).toHaveLength(1)
    expect(result.current.trajectory.steps[0]).toEqual(mockStep)
    expect(result.current.trajectory.currentStep).toBe(0)
  })

  it('should reset trajectory state with clearTrajectory', () => {
    const { result } = renderHook(() => useStore())
    const mockStep: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0]
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(mockStep)
    })

    expect(result.current.trajectory.steps).toHaveLength(1)

    act(() => {
      result.current.clearTrajectory()
    })

    expect(result.current.trajectory).toEqual({
      steps: [],
      isGenerating: false,
      currentStep: -1,
      prompt: ''
    })
  })

  it('should update isGenerating flag with setGenerating', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.setGenerating(true)
    })

    expect(result.current.trajectory.isGenerating).toBe(true)

    act(() => {
      result.current.setGenerating(false)
    })

    expect(result.current.trajectory.isGenerating).toBe(false)
  })
})
