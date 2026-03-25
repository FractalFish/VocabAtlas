import { create } from 'zustand'
import type { Embedding } from '../types'

interface AppState {
  embeddings: Embedding[]
  clusters: number[]
  modelProvider: string
  selectedEmbedding: number | null
  
  setEmbeddings: (embeddings: Embedding[]) => void
  addEmbedding: (embedding: Embedding) => void
  removeEmbedding: (id: number) => void
  clearEmbeddings: () => void
  setClusters: (clusters: number[]) => void
  setModelProvider: (provider: string) => void
  setSelectedEmbedding: (id: number | null) => void
}

export const useStore = create<AppState>((set) => ({
  embeddings: [],
  clusters: [],
  modelProvider: 'huggingface',
  selectedEmbedding: null,
  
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
  
  setSelectedEmbedding: (selectedEmbedding) => set({ selectedEmbedding })
}))
