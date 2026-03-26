import { create } from 'zustand'
import type { Embedding, LODConfig } from '../types'

interface AppState {
  embeddings: Embedding[]
  clusters: number[]
  modelProvider: string
  selectedEmbedding: number | null
  lodConfig: LODConfig | null
  cameraDistance: number
  
  setEmbeddings: (embeddings: Embedding[]) => void
  addEmbedding: (embedding: Embedding) => void
  removeEmbedding: (id: number) => void
  clearEmbeddings: () => void
  setClusters: (clusters: number[]) => void
  setModelProvider: (provider: string) => void
  setSelectedEmbedding: (id: number | null) => void
  setLODConfig: (config: LODConfig) => void
  setCameraDistance: (distance: number) => void
}

export const useStore = create<AppState>((set) => ({
  embeddings: [],
  clusters: [],
  modelProvider: 'huggingface',
  selectedEmbedding: null,
  lodConfig: null,
  cameraDistance: 5,
  
  setEmbeddings: (embeddings) => set({ embeddings }),
  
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
  
  setCameraDistance: (cameraDistance) => set({ cameraDistance })
}))
