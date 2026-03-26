import axios from 'axios'
import type { EmbeddingResponse, ClusterResult, ReduceResult, LODConfig } from '../types'

const client = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

export const api = {
  health: async () => {
    const { data } = await client.get('/health')
    return data
  },

  embed: async (text: string, provider: string = 'llama-cpp'): Promise<EmbeddingResponse> => {
    const { data } = await client.post('/embed', { text, model_provider: provider })
    return data
  },

  embedBatch: async (texts: string[], provider: string = 'llama-cpp'): Promise<EmbeddingResponse[]> => {
    const requests = texts.map(text => ({ text, model_provider: provider }))
    const { data } = await client.post('/embed/batch', requests)
    return data
  },

  cluster: async (embeddings: number[][], min_cluster_size: number = 5): Promise<ClusterResult> => {
    const { data } = await client.post('/cluster', {
      embeddings,
      min_cluster_size,
      min_samples: 5
    })
    return data
  },

  reduce: async (embeddings: number[][], n_components: number = 3): Promise<ReduceResult> => {
    const { data } = await client.post('/reduce', {
      embeddings,
      n_components,
      n_neighbors: 15,
      min_dist: 0.1
    })
    return data
  },

  loadModel: async (provider: string) => {
    const { data } = await client.post('/load-model', null, { params: { provider_name: provider } })
    return data
  },

  getLODConfig: async (): Promise<LODConfig> => {
    const { data } = await client.get('/lod/config')
    return data
  }
}

export const getLODConfig = async (): Promise<LODConfig> => {
  const { data } = await client.get('/lod/config')
  return data
}
