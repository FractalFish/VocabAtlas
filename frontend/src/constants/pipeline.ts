// Pipeline wizard configurable constants

export const CLUSTER_MIN_CLUSTER_SIZE_RANGE = { min: 2, max: 200, step: 1, default: 30 } as const
export const CLUSTER_MIN_SAMPLES_RANGE = { min: 1, max: 50, step: 1, default: 5 } as const

export const EMBEDDING_SPACE_OPTIONS = [
  { value: 'input_embeddings' as const, label: 'Input Embeddings (token lookup table)', available: true },
  { value: 'last_hidden_states' as const, label: 'Last Hidden States (forward pass)', available: false },
] as const

export const DEFAULT_EMBEDDING_SPACE = 'input_embeddings' as const
export const DEFAULT_RUN_CLUSTERING = true
