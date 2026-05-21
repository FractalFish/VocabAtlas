import { describe, it, expect, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useStore } from './useStore'
import type { Embedding, LODConfig, TrajectoryStep, VocabularyAnnotationResult } from '../types'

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
      position3d: [0, 0, 0],
      clusterId: 0,
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(mockStep)
    })

    expect(result.current.trajectory.steps).toHaveLength(1)
    expect(result.current.trajectory.steps[0]).toEqual(mockStep)
    expect(result.current.trajectory.currentStep).toBe(0)
  })

  it('addTrajectoryStep preserves clusterId: 0', () => {
    const { result } = renderHook(() => useStore())
    const step: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0],
      clusterId: 0,
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(step)
    })

    expect(result.current.trajectory.steps[0].clusterId).toBe(0)
  })

  it('addTrajectoryStep preserves clusterId: -1 (noise)', () => {
    const { result } = renderHook(() => useStore())
    const step: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0],
      clusterId: -1,
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(step)
    })

    expect(result.current.trajectory.steps[0].clusterId).toBe(-1)
  })

  it('addTrajectoryStep preserves clusterId: null', () => {
    const { result } = renderHook(() => useStore())
    const step: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0],
      clusterId: null,
    }

    act(() => {
      result.current.startGeneration('test prompt')
      result.current.addTrajectoryStep(step)
    })

    expect(result.current.trajectory.steps[0].clusterId).toBeNull()
  })

  it('trajectory steps include clusterId in state shape', () => {
    const { result } = renderHook(() => useStore())
    const steps: TrajectoryStep[] = [
      {
        step: 0,
        token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
        topKTokens: [],
        embedding: [0.1, 0.2],
        position3d: [0, 0, 0],
        clusterId: 0,
      },
      {
        step: 1,
        token: { id: 2, text: 'world', logit: 0.8, probability: 0.8 },
        topKTokens: [],
        embedding: [0.3, 0.4],
        position3d: [1, 1, 1],
        clusterId: -1,
      },
      {
        step: 2,
        token: { id: 3, text: 'foo', logit: 0.7, probability: 0.7 },
        topKTokens: [],
        embedding: [0.5, 0.6],
        position3d: [2, 2, 2],
        clusterId: null,
      },
    ]

    act(() => {
      result.current.startGeneration('test prompt')
      steps.forEach((s) => result.current.addTrajectoryStep(s))
    })

    expect(result.current.trajectory.steps).toHaveLength(3)
    expect(result.current.trajectory.steps.map((s) => s.clusterId)).toEqual([0, -1, null])
  })

  it('should reset trajectory state with clearTrajectory', () => {
    const { result } = renderHook(() => useStore())
    const mockStep: TrajectoryStep = {
      step: 0,
      token: { id: 1, text: 'hello', logit: 0.9, probability: 0.9 },
      topKTokens: [],
      embedding: [0.1, 0.2],
      position3d: [0, 0, 0],
      clusterId: 0,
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

  // ── hoveredVocabTokenId ────────────────────────────────────────────────────

  it('should have null hoveredVocabTokenId initially', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.hoveredVocabTokenId).toBeNull()
  })

  it('should set and clear hoveredVocabTokenId', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setHoveredVocabTokenId(42) })
    expect(result.current.hoveredVocabTokenId).toBe(42)

    act(() => { result.current.setHoveredVocabTokenId(null) })
    expect(result.current.hoveredVocabTokenId).toBeNull()
  })

  // ── cameraFocusTarget ─────────────────────────────────────────────────────

  it('should set and clear cameraFocusTarget', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setCameraFocusTarget([1, 2, 3]) })
    expect(result.current.cameraFocusTarget).toEqual([1, 2, 3])

    act(() => { result.current.setCameraFocusTarget(null) })
    expect(result.current.cameraFocusTarget).toBeNull()
  })

  // ── cluster state cascades ────────────────────────────────────────────────

  it('setClusterResult clears annotationResult, validationResult and selectedClusterIds', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.setAnnotationResult({ annotator: 'wordnet', clusterAnnotations: [], wnLabelledTokens: 5, totalTokens: 10 })
      result.current.setValidationResult({ metrics: { nmi: 0.5, ari: 0.4, silhouette: 0.3, calinskiHarabasz: null, nClusters: 2, noiseFraction: 0, wnLabelledTokens: 10, wnEvaluatedTokens: 20 }, clusterAnnotations: [] })
      result.current.setSelectedClusterIds([2, 3])
    })
    expect(result.current.annotationResult).not.toBeNull()
    expect(result.current.validationResult).not.toBeNull()
    expect(result.current.selectedClusterIds).toEqual([2, 3])

    act(() => {
      result.current.setClusterResult({
        clusters: [],
        tokenClusterIds: [],
        nClusters: 0,
        noiseFraction: 0,
        totalTokens: 0,
        minClusterSize: 5,
        minSamples: 3,
        embeddingSpace: null,
      })
    })

    expect(result.current.annotationResult).toBeNull()
    expect(result.current.validationResult).toBeNull()
    expect(result.current.selectedClusterIds).toEqual([])
  })

  it('setVocabularyPositions clears clusterResult, annotationResult, validationResult, and selectedClusterIds', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.setClusterResult({ clusters: [], tokenClusterIds: [], nClusters: 2, noiseFraction: 0, totalTokens: 10, minClusterSize: 5, minSamples: 3, embeddingSpace: null })
      result.current.setAnnotationResult({ annotator: 'wordnet', clusterAnnotations: [], wnLabelledTokens: 5, totalTokens: 10 })
      result.current.setValidationResult({ metrics: { nmi: 0.5, ari: 0.4, silhouette: 0.3, calinskiHarabasz: null, nClusters: 2, noiseFraction: 0, wnLabelledTokens: 10, wnEvaluatedTokens: 20 }, clusterAnnotations: [] })
      result.current.setSelectedClusterIds([1])
    })
    expect(result.current.clusterResult).not.toBeNull()
    expect(result.current.annotationResult).not.toBeNull()
    expect(result.current.selectedClusterIds).toEqual([1])

    act(() => {
      result.current.setVocabularyPositions(null)
    })

    expect(result.current.clusterResult).toBeNull()
    expect(result.current.annotationResult).toBeNull()
    expect(result.current.validationResult).toBeNull()
    expect(result.current.selectedClusterIds).toEqual([])
  })

  it('toggleSelectedClusterId adds and removes cluster ids', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.toggleSelectedClusterId(5) })
    expect(result.current.selectedClusterIds).toEqual([5])

    act(() => { result.current.toggleSelectedClusterId(8) })
    expect(result.current.selectedClusterIds).toEqual([5, 8])

    act(() => { result.current.toggleSelectedClusterId(5) })
    expect(result.current.selectedClusterIds).toEqual([8])
  })

  // ── multi-select toggles ──────────────────────────────────────────────────

  it('toggleSelectedStepIndex adds index on first call and removes on second', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.toggleSelectedStepIndex(2) })
    expect(result.current.selectedStepIndices).toEqual([2])

    act(() => { result.current.toggleSelectedStepIndex(5) })
    expect(result.current.selectedStepIndices).toEqual([2, 5])

    act(() => { result.current.toggleSelectedStepIndex(2) })
    expect(result.current.selectedStepIndices).toEqual([5])
  })

  it('toggleSelectedAltTokenPair adds pair on first call and removes on second', () => {
    const { result } = renderHook(() => useStore())
    const pair = { stepIndex: 1, tokenId: 99 }

    act(() => { result.current.toggleSelectedAltTokenPair(pair) })
    expect(result.current.selectedAltTokenPairs).toHaveLength(1)
    expect(result.current.selectedAltTokenPairs[0]).toEqual(pair)

    act(() => { result.current.toggleSelectedAltTokenPair(pair) })
    expect(result.current.selectedAltTokenPairs).toHaveLength(0)
  })

  it('startGeneration clears selectedStepIndices and selectedAltTokenPairs', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.toggleSelectedStepIndex(0)
      result.current.toggleSelectedAltTokenPair({ stepIndex: 0, tokenId: 5 })
    })
    expect(result.current.selectedStepIndices).toHaveLength(1)
    expect(result.current.selectedAltTokenPairs).toHaveLength(1)

    act(() => { result.current.startGeneration('hello') })
    expect(result.current.selectedStepIndices).toHaveLength(0)
    expect(result.current.selectedAltTokenPairs).toHaveLength(0)
  })

  // ── annotationResult ──────────────────────────────────────────────────────

  it('should have null annotationResult initially', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.annotationResult).toBeNull()
  })

  it('setAnnotationResult stores and clears annotation result', () => {
    const { result } = renderHook(() => useStore())
    const mockAnnotation: VocabularyAnnotationResult = {
      annotator: 'wordnet',
      clusterAnnotations: [{ clusterId: 0, dominantSupersense: 'noun.person', dominantSupersensePct: 0.8, coverage: 0.6 }],
      wnLabelledTokens: 100,
      totalTokens: 500,
    }

    act(() => { result.current.setAnnotationResult(mockAnnotation) })
    expect(result.current.annotationResult).toEqual(mockAnnotation)

    act(() => { result.current.setAnnotationResult(null) })
    expect(result.current.annotationResult).toBeNull()
  })

  // ── selectedVocabTokenIds ─────────────────────────────────────────────────

  it('should have empty selectedVocabTokenIds initially', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.selectedVocabTokenIds).toEqual([])
  })

  it('setSelectedVocabTokenIds replaces selection', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setSelectedVocabTokenIds([10, 20]) })
    expect(result.current.selectedVocabTokenIds).toEqual([10, 20])

    act(() => { result.current.setSelectedVocabTokenIds([30]) })
    expect(result.current.selectedVocabTokenIds).toEqual([30])
  })

  it('toggleSelectedVocabTokenId adds and removes', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.toggleSelectedVocabTokenId(5) })
    expect(result.current.selectedVocabTokenIds).toEqual([5])

    act(() => { result.current.toggleSelectedVocabTokenId(7) })
    expect(result.current.selectedVocabTokenIds).toEqual([5, 7])

    act(() => { result.current.toggleSelectedVocabTokenId(5) })
    expect(result.current.selectedVocabTokenIds).toEqual([7])
  })

  it('setVocabularyPositions clears selectedVocabTokenIds', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setSelectedVocabTokenIds([1, 2, 3]) })
    expect(result.current.selectedVocabTokenIds).toHaveLength(3)

    act(() => { result.current.setVocabularyPositions(null) })
    expect(result.current.selectedVocabTokenIds).toEqual([])
  })

  // ── cameraFocusBounds ─────────────────────────────────────────────────────

  it('should have null cameraFocusBounds initially', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.cameraFocusBounds).toBeNull()
  })

  it('setCameraFocusBounds stores and clears bounds', () => {
    const { result } = renderHook(() => useStore())
    const bounds = { centroid: [1, 2, 3] as [number, number, number], radius: 5 }

    act(() => { result.current.setCameraFocusBounds(bounds) })
    expect(result.current.cameraFocusBounds).toEqual(bounds)

    act(() => { result.current.setCameraFocusBounds(null) })
    expect(result.current.cameraFocusBounds).toBeNull()
  })

  // ── showTopKAlternatives ──────────────────────────────────────────────────

  it('showTopKAlternatives defaults to true', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.visualizationParams.showTopKAlternatives).toBe(true)
  })

  it('setShowTopKAlternatives toggles the flag', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setShowTopKAlternatives(false) })
    expect(result.current.visualizationParams.showTopKAlternatives).toBe(false)

    act(() => { result.current.setShowTopKAlternatives(true) })
    expect(result.current.visualizationParams.showTopKAlternatives).toBe(true)
  })

  // ── generation sampling params ────────────────────────────────────────────

  it('DEFAULT_GENERATION_PARAMS includes temperature, topK, topP', () => {
    const { result } = renderHook(() => useStore())
    const params = result.current.generationParams

    expect(params.temperature).toBe(0.7)
    expect(params.topK).toBe(10)
    expect(params.topP).toBe(0.9)
  })

  it('setTemperature updates temperature in generationParams', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setTemperature(1.5) })
    expect(result.current.generationParams.temperature).toBe(1.5)

    act(() => { result.current.setTemperature(0.0) })
    expect(result.current.generationParams.temperature).toBe(0.0)
  })

  it('setTopK updates topK in generationParams', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setTopK(50) })
    expect(result.current.generationParams.topK).toBe(50)

    act(() => { result.current.setTopK(1) })
    expect(result.current.generationParams.topK).toBe(1)
  })

  it('setTopP updates topP in generationParams', () => {
    const { result } = renderHook(() => useStore())

    act(() => { result.current.setTopP(0.95) })
    expect(result.current.generationParams.topP).toBe(0.95)

    act(() => { result.current.setTopP(0.01) })
    expect(result.current.generationParams.topP).toBe(0.01)
  })

  it('setGenerationParams updates sampling params via partial update', () => {
    const { result } = renderHook(() => useStore())

    act(() => {
      result.current.setGenerationParams({ temperature: 1.2, topK: 25, topP: 0.85 })
    })

    expect(result.current.generationParams.temperature).toBe(1.2)
    expect(result.current.generationParams.topK).toBe(25)
    expect(result.current.generationParams.topP).toBe(0.85)
  })

  // ── Pipeline Wizard ───────────────────────────────────────────────────────

  it('pipeline defaults to step 0 with all pending', () => {
    const { result } = renderHook(() => useStore())
    expect(result.current.pipeline.currentStep).toBe(0)
    expect(result.current.pipeline.steps[0].status).toBe('pending')
    expect(result.current.pipeline.steps[1].status).toBe('pending')
    expect(result.current.pipeline.steps[2].status).toBe('pending')
    expect(result.current.pipeline.steps[3].status).toBe('pending')
  })

  it('setPipelineCurrentStep updates current step', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineCurrentStep(2) })
    expect(result.current.pipeline.currentStep).toBe(2)
  })

  it('setPipelineStepStatus updates individual step status', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineStepStatus(0, 'complete') })
    expect(result.current.pipeline.steps[0].status).toBe('complete')
    expect(result.current.pipeline.steps[1].status).toBe('pending')
  })

  it('setPipelineStepConfig merges config per step', () => {
    const { result } = renderHook(() => useStore())
    act(() => { result.current.setPipelineStepConfig(2, { projectionMethod: 'pca' }) })
    expect(result.current.pipeline.steps[2].config.projectionMethod).toBe('pca')
    act(() => { result.current.setPipelineStepConfig(2, { projectionParams: { n_components: 3 } }) })
    expect(result.current.pipeline.steps[2].config.projectionMethod).toBe('pca')
    expect(result.current.pipeline.steps[2].config.projectionParams).toEqual({ n_components: 3 })
  })

  it('invalidatePipelineSteps resets downstream steps to pending', () => {
    const { result } = renderHook(() => useStore())
    act(() => {
      result.current.setPipelineStepStatus(0, 'complete')
      result.current.setPipelineStepStatus(1, 'complete')
      result.current.setPipelineStepStatus(2, 'complete')
      result.current.setPipelineStepStatus(3, 'complete')
    })
    act(() => { result.current.invalidatePipelineSteps(2) })
    expect(result.current.pipeline.steps[0].status).toBe('complete')
    expect(result.current.pipeline.steps[1].status).toBe('complete')
    expect(result.current.pipeline.steps[2].status).toBe('pending')
    expect(result.current.pipeline.steps[3].status).toBe('pending')
  })
})
