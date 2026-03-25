export interface Embedding {
  id: number
  position: [number, number, number]
  label: string
  text: string
  vector: number[]
}

export interface ClusterResult {
  labels: number[]
  probabilities: number[] | null
  num_clusters: number
  num_noise: number
}

export interface ReduceResult {
  coordinates: number[][]
  n_components: number
  original_dimensions: number
  reduced_dimensions: number
}

export interface EmbeddingResponse {
  embedding: number[]
  model: string
  provider: string
  dimensions: number
}
