import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Embedding, LODConfig, TrajectoryState, TrajectoryStep, VocabularyPositions, VocabularyClusterResult, VocabularyValidationResult, VocabularyAnnotationResult } from '../types'

interface VisualizationParams {
  nodeSize: number
  linkThickness: number
  textOpacity: number
  labelFadeDistance: number
  lodDistances: [number, number, number, number]
  vocabSpread: number
  showTopKAlternatives: boolean
  showTopKOnInteractionOnly: boolean
  pointOpacity: number
  connectionOpacity: number
}

interface GenerationParams {
  trajectoryMaxTokens: number
  useCustomTokenLimit: boolean
  dynamicMaxCap: number
  stopSequences: string[]
  enableRepetitionDetection: boolean
  repetitionWindow: number
  temperature: number
  topK: number
  topP: number
}

interface SceneParams {
  autoRotate: boolean
  autoRotateSpeed: number
  showAxes: boolean
  showGrid: boolean
  backgroundColor: string
  ambientIntensity: number
  fov: number
}

export interface PipelineStepConfig {
  provider?: string
  modelName?: string
  embeddingSpace?: 'input_embeddings' | 'last_hidden_states'
  projectionMethod?: string
  projectionParams?: Record<string, unknown>
  clusteringMethod?: string
  clusteringParams?: Record<string, unknown>
}

export type PipelineStepStatus = 'pending' | 'active' | 'complete' | 'error'

export interface PipelineState {
  currentStep: number
  steps: Record<0 | 1 | 2 | 3, { status: PipelineStepStatus; config: PipelineStepConfig }>
}

export interface LoadingStatus {
  stage: 'idle' | 'loading_model' | 'extracting_embeddings' | 'fitting_umap' | 'annotating_vocabulary' | 'ready' | 'error'
  message: string
  progress: number | null
  error: string | null
  modelName: string | null
  vocabSize: number | null
}

interface AppState {
  embeddings: Embedding[]
  clusters: number[]
  modelProvider: string
  modelName: string
  selectedEmbedding: number | null
  selectedStepIndex: number | null
  lodConfig: LODConfig | null
  cameraDistance: number
  trajectory: TrajectoryState
  vocabularyPositions: VocabularyPositions | null
  vocabularyLoading: boolean
  vocabularyError: string | null
  clusterResult: VocabularyClusterResult | null
  clusterLoading: boolean
  clusterError: string | null
  annotationResult: VocabularyAnnotationResult | null
  annotationLoading: boolean
  annotationError: string | null
  validationResult: VocabularyValidationResult | null
  validationLoading: boolean
  validationError: string | null
  selectedClusterIds: number[]
  visualizationParams: VisualizationParams
  sceneParams: SceneParams
  generationParams: GenerationParams
  pipeline: PipelineState
  loadingStatus: LoadingStatus
  statusStreamConnected: boolean

  setEmbeddings: (embeddings: Embedding[] | ((prev: Embedding[]) => Embedding[])) => void
  addEmbedding: (embedding: Embedding) => void
  removeEmbedding: (id: number) => void
  clearEmbeddings: () => void
  setClusters: (clusters: number[]) => void
  setModelProvider: (provider: string) => void
  setModelName: (name: string) => void
  setSelectedEmbedding: (id: number | null) => void
  setSelectedStepIndex: (index: number | null) => void
  setLODConfig: (config: LODConfig | null) => void
  setCameraDistance: (distance: number) => void

  startGeneration: (prompt: string, modelName?: string) => void
  addTrajectoryStep: (step: TrajectoryStep) => void
  clearTrajectory: () => void
  setGenerating: (isGenerating: boolean) => void

  // Vocabulary UMAP actions
  setVocabularyPositions: (positions: VocabularyPositions | null) => void
  setVocabularyLoading: (loading: boolean) => void
  setVocabularyError: (error: string | null) => void
  clearVocabularyPositions: () => void

  // Cluster actions
  setClusterResult: (result: VocabularyClusterResult | null) => void
  setClusterLoading: (loading: boolean) => void
  setClusterError: (error: string | null) => void
  clearClusterResult: () => void

  // Annotation actions
  setAnnotationResult: (result: VocabularyAnnotationResult | null) => void
  setAnnotationLoading: (loading: boolean) => void
  setAnnotationError: (error: string | null) => void
  clearAnnotationResult: () => void

  // Validation actions
  setValidationResult: (result: VocabularyValidationResult | null) => void
  setValidationLoading: (loading: boolean) => void
  setValidationError: (error: string | null) => void
  setSelectedClusterIds: (ids: number[]) => void
  toggleSelectedClusterId: (id: number) => void

  // Visualization parameters actions
  setVisualizationParams: (params: Partial<VisualizationParams>) => void
  setNodeSize: (nodeSize: number) => void
  setLinkThickness: (linkThickness: number) => void
  setTextOpacity: (textOpacity: number) => void
  setLabelFadeDistance: (labelFadeDistance: number) => void
  setLodDistances: (lodDistances: [number, number, number, number]) => void
  setVocabSpread: (vocabSpread: number) => void
  setShowTopKAlternatives: (show: boolean) => void
  setShowTopKOnInteractionOnly: (show: boolean) => void
  setPointOpacity: (opacity: number) => void
  setConnectionOpacity: (opacity: number) => void

  // Generation parameters actions
  setGenerationParams: (params: Partial<GenerationParams>) => void
  setTrajectoryMaxTokens: (maxTokens: number) => void
  setUseCustomTokenLimit: (useCustom: boolean) => void
  setTemperature: (temperature: number) => void
  setTopK: (topK: number) => void
  setTopP: (topP: number) => void

  // Pipeline wizard actions
  setPipelineCurrentStep: (step: number) => void
  setPipelineStepStatus: (step: number, status: PipelineStepStatus) => void
  setPipelineStepConfig: (step: number, config: Partial<PipelineStepConfig>) => void
  invalidatePipelineSteps: (fromStep: number) => void
  completePipelineStep: (step: number) => void
  resetPipeline: () => void

  // Scene parameters actions
  setSceneParams: (params: Partial<SceneParams>) => void
  setAutoRotate: (autoRotate: boolean) => void
  setAutoRotateSpeed: (speed: number) => void
  setShowAxes: (show: boolean) => void
  setShowGrid: (show: boolean) => void
  setBackgroundColor: (color: string) => void
  setAmbientIntensity: (intensity: number) => void
  setFov: (fov: number) => void

  // Loading status actions
  setLoadingStatus: (status: LoadingStatus) => void
  setStatusStreamConnected: (connected: boolean) => void

  // Camera focus — set a world-space position for the camera to animate to
  cameraFocusTarget: [number, number, number] | null
  setCameraFocusTarget: (target: [number, number, number] | null) => void
  // Camera bounds focus — animate camera to show an entire region (centroid + radius)
  cameraFocusBounds: { centroid: [number, number, number]; radius: number } | null
  setCameraFocusBounds: (bounds: { centroid: [number, number, number]; radius: number } | null) => void
  refocusTrajectory: () => void  // re-trigger trajectory-overview focus
  refocusRequestId: number

  // Hover and multi-select state
  hoveredStepIndex: number | null
  setHoveredStepIndex: (index: number | null) => void
  hoveredAltToken: { stepIndex: number; tokenId: number } | null
  setHoveredAltToken: (pair: { stepIndex: number; tokenId: number } | null) => void
  hoveredVocabTokenId: number | null
  setHoveredVocabTokenId: (id: number | null) => void
  selectedVocabTokenIds: number[]
  setSelectedVocabTokenIds: (ids: number[]) => void
  toggleSelectedVocabTokenId: (id: number) => void
  selectedStepIndices: number[]
  setSelectedStepIndices: (indices: number[]) => void
  toggleSelectedStepIndex: (index: number) => void
  selectedAltTokenPairs: Array<{ stepIndex: number; tokenId: number }>
  setSelectedAltTokenPairs: (pairs: Array<{ stepIndex: number; tokenId: number }>) => void
  toggleSelectedAltTokenPair: (pair: { stepIndex: number; tokenId: number }) => void
}

export const DEFAULT_VIS_PARAMS = {
  nodeSize: 0.03,
  linkThickness: 2,
  textOpacity: 1.0,
  labelFadeDistance: 30,
  lodDistances: [0, 10, 25, 50] as [number, number, number, number],
  vocabSpread: 1.0,
  showTopKAlternatives: true,
  showTopKOnInteractionOnly: false,
  pointOpacity: 1.0,
  connectionOpacity: 1.0,
}

export const DEFAULT_GENERATION_PARAMS: GenerationParams = {
  trajectoryMaxTokens: 30,
  useCustomTokenLimit: true,
  dynamicMaxCap: 150,
  stopSequences: ['<|im_end|>', '<|endoftext|>', '</s>', '<|eot_id|>'],
  enableRepetitionDetection: true,
  repetitionWindow: 24,
  temperature: 0.7,
  topK: 10,
  topP: 0.9,
}

export const DEFAULT_SCENE_PARAMS = {
  autoRotate: false,
  autoRotateSpeed: 1.0,
  showAxes: true,
  showGrid: true,
  backgroundColor: '#1a1a1a',
  ambientIntensity: 0.5,
  fov: 50,
}

export const useStore = create(
  persist<AppState>(
    (set) => ({
  embeddings: [],
  clusters: [],
  modelProvider: 'huggingface',
  modelName: '',
  selectedEmbedding: null,
  selectedStepIndex: null,
  lodConfig: null,
  cameraDistance: 5,
  trajectory: {
    steps: [],
    isGenerating: false,
    currentStep: -1,
    prompt: '',
  },
  vocabularyPositions: null,
  vocabularyLoading: false,
  vocabularyError: null,
  clusterResult: null,
  clusterLoading: false,
  clusterError: null,
  annotationResult: null,
  annotationLoading: false,
  annotationError: null,
  validationResult: null,
  validationLoading: false,
  validationError: null,
  selectedClusterIds: [],
  visualizationParams: { ...DEFAULT_VIS_PARAMS },
  sceneParams: { ...DEFAULT_SCENE_PARAMS },
  generationParams: { ...DEFAULT_GENERATION_PARAMS },
  pipeline: {
    currentStep: 0,
    steps: {
      0: { status: 'pending', config: {} },
      1: { status: 'pending', config: {} },
      2: { status: 'pending', config: {} },
      3: { status: 'pending', config: {} },
    },
  },
  loadingStatus: {
    stage: 'idle',
    message: 'Initializing...',
    progress: null,
    detail: null,
    error: null,
    modelName: null,
    vocabSize: null,
  },
  statusStreamConnected: true,
  cameraFocusTarget: null,
  cameraFocusBounds: null,
  refocusRequestId: 0,
  hoveredStepIndex: null,
  hoveredAltToken: null,
  hoveredVocabTokenId: null,
  selectedVocabTokenIds: [],
  selectedStepIndices: [],
  selectedAltTokenPairs: [],

  setEmbeddings: (embeddings) => set((state) => ({
    embeddings: typeof embeddings === 'function' ? embeddings(state.embeddings) : embeddings
  })),

  addEmbedding: (embedding) => set((state) => ({
    embeddings: [...state.embeddings, embedding]
  })),

  removeEmbedding: (id) => set((state) => ({
    embeddings: state.embeddings.filter(e => e.id !== id)
  })),

  clearEmbeddings: () => set({ embeddings: [], clusters: [] }),

  setClusters: (clusters) => set({ clusters }),

  setModelProvider: (modelProvider) => set({ modelProvider }),

  setModelName: (modelName) => set({ modelName }),

  setSelectedEmbedding: (selectedEmbedding) => set({ selectedEmbedding }),

  setSelectedStepIndex: (selectedStepIndex) => set({ selectedStepIndex }),

  setLODConfig: (lodConfig) => set({ lodConfig }),

  setCameraDistance: (cameraDistance) => set({ cameraDistance }),

  startGeneration: (prompt, modelName) => set({
    trajectory: { steps: [], isGenerating: true, currentStep: -1, prompt, modelName },
    selectedStepIndices: [],
    selectedAltTokenPairs: [],
    hoveredStepIndex: null,
    hoveredAltToken: null,
  }),

  addTrajectoryStep: (step) => set((state) => ({
    trajectory: {
      ...state.trajectory,
      steps: [...state.trajectory.steps, step],
      currentStep: step.step,
    }
  })),

  clearTrajectory: () => set({
    trajectory: { steps: [], isGenerating: false, currentStep: -1, prompt: '' },
    selectedStepIndices: [],
    selectedAltTokenPairs: [],
    hoveredStepIndex: null,
    hoveredAltToken: null,
  }),

  setGenerating: (isGenerating) => set((state) => ({
    trajectory: { ...state.trajectory, isGenerating }
  })),

  // Vocabulary UMAP actions — switching positions invalidates all downstream cluster state
  setVocabularyPositions: (vocabularyPositions) => set({
    vocabularyPositions,
    clusterResult: null,
    annotationResult: null,
    validationResult: null,
    selectedClusterIds: [],
    selectedVocabTokenIds: [],
  }),
  setVocabularyLoading: (vocabularyLoading) => set({ vocabularyLoading }),
  setVocabularyError: (vocabularyError) => set({ vocabularyError }),
  clearVocabularyPositions: () => set({
    vocabularyPositions: null,
    clusterResult: null,
    annotationResult: null,
    validationResult: null,
    selectedClusterIds: [],
    selectedVocabTokenIds: [],
  }),

  // Cluster actions — re-clustering clears stale annotation + validation + selection
  setClusterResult: (clusterResult) => set({
    clusterResult,
    annotationResult: null,
    validationResult: null,
    selectedClusterIds: [],
  }),
  setClusterLoading: (clusterLoading) => set({ clusterLoading }),
  setClusterError: (clusterError) => set({ clusterError }),
  clearClusterResult: () => set({
    clusterResult: null,
    annotationResult: null,
    validationResult: null,
    selectedClusterIds: [],
  }),

  // Annotation actions
  setAnnotationResult: (annotationResult) => set({ annotationResult }),
  setAnnotationLoading: (annotationLoading) => set({ annotationLoading }),
  setAnnotationError: (annotationError) => set({ annotationError }),
  clearAnnotationResult: () => set({
    annotationResult: null,
    validationResult: null,
    annotationError: null,
    validationError: null,
  }),

  // Validation actions
  setValidationResult: (validationResult) => set({ validationResult }),
  setValidationLoading: (validationLoading) => set({ validationLoading }),
  setValidationError: (validationError) => set({ validationError }),
  setSelectedClusterIds: (selectedClusterIds) => set({ selectedClusterIds }),
  toggleSelectedClusterId: (id) => set((s) => ({
    selectedClusterIds: s.selectedClusterIds.includes(id)
      ? s.selectedClusterIds.filter((c) => c !== id)
      : [...s.selectedClusterIds, id],
  })),

  // Visualization parameters actions
  setVisualizationParams: (params) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, ...params }
  })),
  setNodeSize: (nodeSize) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, nodeSize }
  })),
  setLinkThickness: (linkThickness) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, linkThickness }
  })),
  setTextOpacity: (textOpacity) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, textOpacity }
  })),
  setLabelFadeDistance: (labelFadeDistance) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, labelFadeDistance }
  })),
  setLodDistances: (lodDistances) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, lodDistances }
  })),
  setVocabSpread: (vocabSpread) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, vocabSpread }
  })),
  setShowTopKAlternatives: (showTopKAlternatives) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, showTopKAlternatives }
  })),
  setShowTopKOnInteractionOnly: (showTopKOnInteractionOnly) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, showTopKOnInteractionOnly }
  })),
  setPointOpacity: (pointOpacity) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, pointOpacity }
  })),
  setConnectionOpacity: (connectionOpacity) => set((state) => ({
    visualizationParams: { ...state.visualizationParams, connectionOpacity }
  })),

  // Generation parameters actions
  setGenerationParams: (params) => set((state) => ({
    generationParams: { ...state.generationParams, ...params }
  })),
  setTrajectoryMaxTokens: (trajectoryMaxTokens) => set((state) => ({
    generationParams: { ...state.generationParams, trajectoryMaxTokens }
  })),
  setUseCustomTokenLimit: (useCustomTokenLimit) => set((state) => ({
    generationParams: { ...state.generationParams, useCustomTokenLimit }
  })),
  setTemperature: (temperature) => set((state) => ({
    generationParams: { ...state.generationParams, temperature }
  })),
  setTopK: (topK) => set((state) => ({
    generationParams: { ...state.generationParams, topK }
  })),
  setTopP: (topP) => set((state) => ({
    generationParams: { ...state.generationParams, topP }
  })),

  // Pipeline wizard actions
  setPipelineCurrentStep: (currentStep) => set((state) => ({
    pipeline: { ...state.pipeline, currentStep }
  })),
  setPipelineStepStatus: (step, status) => set((state) => ({
    pipeline: {
      ...state.pipeline,
      steps: {
        ...state.pipeline.steps,
        [step]: { ...state.pipeline.steps[step], status }
      }
    }
  })),
  setPipelineStepConfig: (step, config) => set((state) => ({
    pipeline: {
      ...state.pipeline,
      steps: {
        ...state.pipeline.steps,
        [step]: { ...state.pipeline.steps[step], config: { ...state.pipeline.steps[step].config, ...config } }
      }
    }
  })),
  // Resets status of fromStep and all downstream steps to 'pending'.
  // Config is deliberately preserved so users don't lose their parameter
  // choices when re-running an upstream step.
  invalidatePipelineSteps: (fromStep) => set((state) => {
    const newSteps = { ...state.pipeline.steps }
    const stepIds = Object.keys(state.pipeline.steps).map(Number).sort((a, b) => a - b)
    for (const stepId of stepIds) {
      if (stepId >= fromStep) {
        newSteps[stepId] = { ...newSteps[stepId], status: 'pending' }
      }
    }
    return { pipeline: { ...state.pipeline, steps: newSteps } }
  }),
  completePipelineStep: (step) => set((state) => {
    const newSteps = { ...state.pipeline.steps }
    newSteps[step] = { ...newSteps[step], status: 'complete' }
    const stepIds = Object.keys(state.pipeline.steps).map(Number).sort((a, b) => a - b)
    const nextStep = stepIds.find((id) => id > step)
    return {
      pipeline: {
        ...state.pipeline,
        // Only auto-advance when completing the step the user is currently on.
        // Back-navigating and re-completing a step intentionally keeps you there.
        currentStep: nextStep !== undefined && state.pipeline.currentStep === step ? nextStep : state.pipeline.currentStep,
        steps: newSteps
      }
    }
  }),
  resetPipeline: () => set((state) => ({
    pipeline: {
      currentStep: 0,
      steps: {
        0: { status: 'pending', config: state.pipeline.steps[0].config },
        1: { status: 'pending', config: state.pipeline.steps[1].config },
        2: { status: 'pending', config: state.pipeline.steps[2].config },
        3: { status: 'pending', config: state.pipeline.steps[3].config },
      },
    },
  })),

  // Scene parameters actions
  setSceneParams: (params) => set((state) => ({
    sceneParams: { ...state.sceneParams, ...params }
  })),
  setAutoRotate: (autoRotate) => set((state) => ({
    sceneParams: { ...state.sceneParams, autoRotate }
  })),
  setAutoRotateSpeed: (autoRotateSpeed) => set((state) => ({
    sceneParams: { ...state.sceneParams, autoRotateSpeed }
  })),
  setShowAxes: (showAxes) => set((state) => ({
    sceneParams: { ...state.sceneParams, showAxes }
  })),
  setShowGrid: (showGrid) => set((state) => ({
    sceneParams: { ...state.sceneParams, showGrid }
  })),
  setBackgroundColor: (backgroundColor) => set((state) => ({
    sceneParams: { ...state.sceneParams, backgroundColor }
  })),
  setAmbientIntensity: (ambientIntensity) => set((state) => ({
    sceneParams: { ...state.sceneParams, ambientIntensity }
  })),
  setFov: (fov) => set((state) => ({
    sceneParams: { ...state.sceneParams, fov }
  })),

  // Loading status actions
  setLoadingStatus: (loadingStatus) => set({ loadingStatus }),
  setStatusStreamConnected: (statusStreamConnected) => set({ statusStreamConnected }),

  // Camera focus actions
  setCameraFocusTarget: (cameraFocusTarget) => set({ cameraFocusTarget }),
  setCameraFocusBounds: (cameraFocusBounds) => set({ cameraFocusBounds }),
  refocusTrajectory: () => set((s) => ({ refocusRequestId: s.refocusRequestId + 1 })),

  // Hover / multi-select actions
  setHoveredStepIndex: (hoveredStepIndex) => set({ hoveredStepIndex }),
  setHoveredAltToken: (hoveredAltToken) => set({ hoveredAltToken }),
  setHoveredVocabTokenId: (hoveredVocabTokenId) => set({ hoveredVocabTokenId }),
  setSelectedVocabTokenIds: (selectedVocabTokenIds) => set({ selectedVocabTokenIds }),
  toggleSelectedVocabTokenId: (id) => set((s) => ({
    selectedVocabTokenIds: s.selectedVocabTokenIds.includes(id)
      ? s.selectedVocabTokenIds.filter((v) => v !== id)
      : [...s.selectedVocabTokenIds, id],
  })),
  setSelectedStepIndices: (selectedStepIndices) => set({ selectedStepIndices }),
  toggleSelectedStepIndex: (index) => set((s) => ({
    selectedStepIndices: s.selectedStepIndices.includes(index)
      ? s.selectedStepIndices.filter((i) => i !== index)
      : [...s.selectedStepIndices, index],
  })),
  setSelectedAltTokenPairs: (selectedAltTokenPairs) => set({ selectedAltTokenPairs }),
  toggleSelectedAltTokenPair: ({ stepIndex, tokenId }) => set((s) => {
    const exists = s.selectedAltTokenPairs.some(p => p.stepIndex === stepIndex && p.tokenId === tokenId)
    return {
      selectedAltTokenPairs: exists
        ? s.selectedAltTokenPairs.filter(p => !(p.stepIndex === stepIndex && p.tokenId === tokenId))
        : [...s.selectedAltTokenPairs, { stepIndex, tokenId }],
    }
  }),
}),  // close state object & arrow function
{
  name: 'vocab-atlas-store',
  partialize: (state) => ({
    visualizationParams: state.visualizationParams,
    sceneParams: state.sceneParams,
  }),
}
))
