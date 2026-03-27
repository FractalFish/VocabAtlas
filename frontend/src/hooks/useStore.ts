import { create } from 'zustand'
import type { Embedding, LODConfig, TrajectoryState, TrajectoryStep, VocabularyPositions } from '../types'

interface AppState {
  embeddings: Embedding[]
  clusters: number[]
  modelProvider: string
  selectedEmbedding: number | null
  lodConfig: LODConfig | null
  cameraDistance: number
  trajectory: TrajectoryState
  vocabularyPositions: VocabularyPositions | null
  vocabularyLoading: boolean
  vocabularyError: string | null
  
  setEmbeddings: (embeddings: Embedding[] | ((prev: Embedding[]) => Embedding[])) => void
  addEmbedding: (embedding: Embedding) => void
  removeEmbedding: (id: number) => void
  clearEmbeddings: () => void
  setClusters: (clusters: number[]) => void
  setModelProvider: (provider: string) => void
  setSelectedEmbedding: (id: number | null) => void
  setLODConfig: (config: LODConfig) => void
  setCameraDistance: (distance: number) => void
  
  startGeneration: (prompt: string) => void
  addTrajectoryStep: (step: TrajectoryStep) => void
  clearTrajectory: () => void
  setGenerating: (isGenerating: boolean) => void
  
  // Vocabulary UMAP actions
  setVocabularyPositions: (positions: VocabularyPositions | null) => void
  setVocabularyLoading: (loading: boolean) => void
  setVocabularyError: (error: string | null) => void
}

export const useStore = create<AppState>((set) => ({
  embeddings: [],
  clusters: [],
  modelProvider: 'huggingface',
  selectedEmbedding: null,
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
  
  setSelectedEmbedding: (selectedEmbedding) => set({ selectedEmbedding }),
  
  setLODConfig: (lodConfig) => set({ lodConfig }),
  
  setCameraDistance: (cameraDistance) => set({ cameraDistance }),
  
  startGeneration: (prompt) => set({ 
    trajectory: { steps: [], isGenerating: true, currentStep: -1, prompt } 
  }),

  addTrajectoryStep: (step) => set((state) => ({
    trajectory: {
      ...state.trajectory,
      steps: [...state.trajectory.steps, step],
      currentStep: step.step,
    }
  })),

  clearTrajectory: () => set({
    trajectory: { steps: [], isGenerating: false, currentStep: -1, prompt: '' }
  }),

  setGenerating: (isGenerating) => set((state) => ({
    trajectory: { ...state.trajectory, isGenerating }
  })),

  // Vocabulary UMAP actions
  setVocabularyPositions: (vocabularyPositions) => set({ vocabularyPositions }),
  setVocabularyLoading: (vocabularyLoading) => set({ vocabularyLoading }),
  setVocabularyError: (vocabularyError) => set({ vocabularyError }),
}))
