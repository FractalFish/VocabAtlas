export interface Embedding {
  id: number
  position: [number, number, number] | null
  label: string
  text: string
  vector: number[]
  model?: string
  provider?: string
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
  position3d?: [number, number, number] | null
}

export interface LODLevel {
  distance: number      // Camera distance threshold
  pointSize: number     // Point size at this level
  segments?: number     // Sphere segments (high detail only)
  useInstancing: boolean
}

export interface LODConfig {
  distances: [number, number, number, number]  // [0, 10, 25, 50]
  levels: LODLevel[]
  maxPoints: number
  adaptiveQuality: boolean
}

export interface TokenInfo {
  id: number
  text: string
  logit: number
  probability: number
}

export interface TrajectoryStep {
  step: number
  token: TokenInfo
  topKTokens: TokenInfo[]
  embedding: number[] | null
  position3d: [number, number, number] | null
  probMassCount?: number // Number of tokens within probability mass (top_p)
  entropy?: number // Shannon entropy of probability distribution (confidence measure)
}

export interface TrajectoryState {
  steps: TrajectoryStep[]
  isGenerating: boolean
  currentStep: number
  prompt: string
  modelName?: string
}

// Vocabulary UMAP types (ADR-008)
export interface VocabularyToken {
  id: number
  text: string
  position: [number, number, number]
}

/**
 * Which embedding space was used to fit the vocabulary UMAP.
 *
 * - `"input_embeddings"`: Token lookup table (pre-transformer). Context-independent,
 *   fast to compute, but does not capture the model's internal computation.
 * - `"last_hidden_states"`: Post-transformer single-token forward pass. Richer
 *   semantics, consistent with `HuggingFaceProvider.generate()` trajectory embeddings
 *   and with the `/api/embed` endpoint.
 */
export type EmbeddingSpace = 'input_embeddings' | 'last_hidden_states'

export interface VocabularyPositions {
  modelName: string
  vocabSize: number
  tokens: VocabularyToken[]
  isCached: boolean
  /** Which embedding space was used to fit the UMAP (default: "input_embeddings"). */
  embeddingSpace: EmbeddingSpace
}

export interface VocabularyStatus {
  isFitted: boolean
  modelName: string | null
  vocabSize: number | null
  cachePath: string | null
  /** Which embedding space was used to fit the UMAP, or null if not yet fitted. */
  embeddingSpace: EmbeddingSpace | null
}

// ==================== Vocabulary Cluster Types ====================

export interface VocabularyCluster {
  id: number
  size: number
  topTokens: string[]
}

export interface VocabularyClusterResult {
  nClusters: number
  noiseFraction: number
  clusters: VocabularyCluster[]
  tokenClusterIds: number[]
  totalTokens: number
  minClusterSize: number
  minSamples: number
  embeddingSpace: string | null
}

// ==================== Vocabulary Annotation Types ====================

export interface VocabularyAnnotationResult {
  annotator: string
  clusterAnnotations: ClusterAnnotation[]
  wnLabelledTokens: number
  totalTokens: number
}

// ==================== Vocabulary Validation Types ====================

export interface ClusterValidationMetrics {
  nmi: number | null
  ari: number | null
  silhouette: number | null
  calinskiHarabasz: number | null
  nClusters: number
  noiseFraction: number
  wnLabelledTokens: number
  wnEvaluatedTokens: number
}

export interface ClusterAnnotation {
  clusterId: number
  dominantSupersense: string | null
  dominantSupersensePct: number
}

export interface VocabularyValidationResult {
  metrics: ClusterValidationMetrics
  clusterAnnotations: ClusterAnnotation[]
}

