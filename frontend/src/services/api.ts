import axios from 'axios'
import type { EmbeddingResponse, ClusterResult, ReduceResult, LODConfig, TrajectoryStep, VocabularyPositions, VocabularyStatus, VocabularyClusterResult, VocabularyAnnotationResult, VocabularyValidationResult, ClusterAnnotation, ClusterValidationMetrics, ProjectionMethodMeta, EmbeddingSpaceMeta, ClusteringMethodMeta } from '../types'

const client = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

export interface ModelMeta {
  model_id: string
  provider: string
  vocab_size: number | null
  architecture: string | null
  hidden_size: number | null
  num_parameters: number | null
  used_storage: number | null
  max_position_embeddings: number | null
  gated: boolean
  compatible: boolean
  compat_warnings: string[]
}

export interface GenerateRequest {
  prompt: string
  model_provider?: string
  max_tokens?: number
  temperature?: number
  top_k?: number
  top_p?: number
  stop_sequences?: string[]
  repetition_window?: number
}

export const streamGenerate = (
  request: GenerateRequest,
  onStep: (step: TrajectoryStep) => void,
  onComplete: (totalSteps: number) => void,
  onError: (error: string) => void,
): AbortController => {
  const controller = new AbortController()
  
  const url = new URL('/api/generate', window.location.origin)
  
  fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: request.prompt,
      model_provider: request.model_provider ?? 'huggingface',
      max_tokens: request.max_tokens ?? 50,
      temperature: request.temperature ?? 0.7,
      top_k: request.top_k ?? 10,
      top_p: request.top_p ?? 0.9,
      ...(request.stop_sequences?.length && request.stop_sequences.length > 0 ? { stop_sequences: request.stop_sequences } : {}),
      ...(request.repetition_window != null ? { repetition_window: request.repetition_window } : {}),
    }),
    signal: controller.signal,
  })
    .then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      if (!response.body) throw new Error('No response body')
      
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      
      const processChunk = async (): Promise<void> => {
        const { done, value } = await reader.read()
        if (done) return
        
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''
        
        let eventType = ''
        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7)
          } else if (line.startsWith('data: ')) {
            let data
            try {
              data = JSON.parse(line.slice(6))
            } catch (parseError) {
              console.error('Failed to parse SSE data:', line.slice(6), parseError)
              continue
            }
            if (eventType === 'trajectory_step') {
              // Convert snake_case to camelCase
              const step: TrajectoryStep = {
                step: data.step,
                token: data.token,
                topKTokens: data.top_k_tokens,
                embedding: data.embedding,
                position3d: data.position_3d,
                entropy: data.entropy ?? undefined,
                clusterId: data.cluster_id ?? null,
              }
              onStep(step)
            } else if (eventType === 'done') {
              onComplete(data.total_steps)
            } else if (eventType === 'error') {
              onError(data.error)
            }
          }
        }
        
        return processChunk()
      }
      
      return processChunk()
    })
    .catch(err => {
      if (err.name !== 'AbortError') {
        onError(err.message)
      }
    })
  
  return controller
}

export interface HealthResponse {
  status: string
  model_loaded: boolean
  provider: string | null
}

export interface LoadingStatus {
  stage: 'idle' | 'loading_model' | 'extracting_embeddings' | 'fitting_umap' | 'annotating_vocabulary' | 'ready' | 'error'
  message: string
  progress: number | null
  error: string | null
  modelName: string | null
  vocabSize: number | null
}

export const api = {
  health: async (): Promise<HealthResponse> => {
    const { data } = await client.get<HealthResponse>('/health')
    return data
  },

  listProviders: async (): Promise<string[]> => {
    const { data } = await client.get<string[]>('/providers')
    return data
  },

  listProvidersWithInfo: async (): Promise<Array<{ value: string; label: string }>> => {
    const { data } = await client.get<Array<{ value: string; label: string }>>('/providers/info')
    return data
  },

  getModelInfo: async (provider: string, modelId: string): Promise<ModelMeta | null> => {
    try {
      const { data } = await client.get<ModelMeta>('/model-info', {
        params: { provider, model_id: modelId },
        timeout: 15000,
      })
      return data
    } catch {
      return null
    }
  },

  listModels: async (provider: string, offset?: number, limit?: number, search?: string): Promise<Array<{ value: string; label: string; description: string; downloads: number | null; likes: number | null; used_storage: number | null; num_parameters: number | null }>> => {
    const params: Record<string, string> = { provider }
    if (offset !== undefined) params.offset = String(offset)
    if (limit !== undefined) params.limit = String(limit)
    if (search) params.search = search
    
    const { data } = await client.get<Array<{ value: string; label: string; description: string; downloads: number | null; likes: number | null; used_storage: number | null; num_parameters: number | null }>>('/models', { params })
    return data
  },

  getCachedModels: async (): Promise<{ repos: Array<{ repo_id: string; repo_type: string; size_bytes: number; last_accessed: string | null; revision_count: number }>; total_size_bytes: number }> => {
    const { data } = await client.get<{ repos: Array<{ repo_id: string; repo_type: string; size_bytes: number; last_accessed: string | null; revision_count: number }>; total_size_bytes: number }>('/models/cache')
    return data
  },

  loadModel: async (provider: string, modelPath: string): Promise<{ status: string; provider: string; model: string }> => {
    const { data } = await client.post('/load-model', {
      provider_name: provider,
      model_path: modelPath,
    })
    return data
  },

  getStatus: async (): Promise<LoadingStatus> => {
    const { data } = await client.get('/status')
    return {
      stage: data.stage,
      message: data.message,
      progress: data.progress,
      error: data.error,
      modelName: data.model_name,
      vocabSize: data.vocab_size,
    }
  },

  // SSE streaming for real-time status updates
  streamStatus: (
    onStatus: (status: LoadingStatus) => void,
    onError?: (error: Event) => void,
    onOpen?: () => void,
  ): { cleanup: () => void; eventSource: EventSource } => {
    const eventSource = new EventSource('/api/status/stream')

    if (onOpen) {
      eventSource.onopen = () => {
        onOpen()
      }
    }
    
    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        onStatus({
          stage: data.stage,
          message: data.message,
          progress: data.progress,
          error: data.error,
          modelName: data.model_name,
          vocabSize: data.vocab_size,
        })
      } catch (e) {
        console.error('Failed to parse status update:', e)
      }
    }
    
    if (onError) {
      eventSource.onerror = onError
    }
    
    return {
      cleanup: () => {
        eventSource.close()
      },
      eventSource,
    }
  },

  embed: async (text: string, provider: string = 'sentence-transformers'): Promise<EmbeddingResponse> => {
    const { data } = await client.post('/embed', { text, model_provider: provider })
    return { ...data, position3d: data.position_3d ?? null }
  },

  embedBatch: async (texts: string[], provider: string = 'sentence-transformers'): Promise<EmbeddingResponse[]> => {
    const requests = texts.map(text => ({ text, model_provider: provider }))
    const { data } = await client.post('/embed/batch', requests)
    return (data as Array<Record<string, unknown>>).map(d => ({ ...d, position3d: d.position_3d ?? null })) as EmbeddingResponse[]
  },

  cluster: async (embeddings: number[][], min_cluster_size: number = 5, min_samples: number = 5): Promise<ClusterResult> => {
    const { data } = await client.post('/cluster', {
      embeddings,
      min_cluster_size,
      min_samples
    })
    return data
  },

  reduce: async (embeddings: number[][], n_components: number = 3): Promise<ReduceResult> => {
    const { data } = await client.post('/reduce', {
      embeddings,
      n_components,
    })
    return data
  },

  getLODConfig: async (): Promise<LODConfig> => {
    const { data } = await client.get<LODConfig>('/lod/config')
    return data
  },

  // Vocabulary UMAP endpoints (ADR-008)
  getVocabularyStatus: async (): Promise<VocabularyStatus> => {
    const { data } = await client.get('/vocabulary/status')
    return {
      isFitted: data.is_fitted,
      modelName: data.model_name,
      vocabSize: data.vocab_size,
      cachePath: data.cache_path,
    }
  },

  clusterVocabulary: async (params: Record<string, unknown> = {}): Promise<VocabularyClusterResult> => {
    const { data } = await client.get('/vocabulary/cluster', {
      params,
      timeout: 0, // no timeout — HDBSCAN on large vocabs can take several minutes
    })
    return {
      nClusters: data.n_clusters,
      noiseFraction: data.noise_fraction,
      clusters: data.clusters.map((c: { id: number; size: number; top_tokens: string[] }) => ({
        id: c.id,
        size: c.size,
        topTokens: c.top_tokens,
      })),
      tokenClusterIds: data.token_cluster_ids,
      totalTokens: data.total_tokens,
      minClusterSize: data.min_cluster_size,
      minSamples: data.min_samples,
      embeddingSpace: data.embedding_space,
    }
  },

  annotateVocabulary: async (annotator: string = 'wordnet', annotatorDepth?: number, includeStructural?: boolean, minDepth?: number, minPurity?: number): Promise<VocabularyAnnotationResult> => {
    const params: Record<string, string | number | boolean> = { annotator }
    if (annotatorDepth !== undefined) params.annotator_depth = annotatorDepth
    if (minDepth !== undefined) params.min_depth = minDepth
    if (minPurity !== undefined) params.min_purity = minPurity
    if (includeStructural) params.include_structural = true
    const { data } = await client.get('/vocabulary/annotate', {
      params,
      timeout: 120000,
    })
    const clusterAnnotations: ClusterAnnotation[] = data.cluster_annotations.map((a: {
      cluster_id: number; dominant_supersense: string | null; dominant_supersense_pct: number; coverage: number; dominant_path: string[] | null;
    }) => ({
      clusterId: a.cluster_id,
      dominantSupersense: a.dominant_supersense,
      dominantSupersensePct: a.dominant_supersense_pct,
      coverage: a.coverage ?? 0,
      dominantPath: a.dominant_path ?? null,
    }))
    return {
      annotator: data.annotator,
      clusterAnnotations,
      wnLabelledTokens: data.wn_labelled_tokens,
      totalTokens: data.total_tokens,
    }
  },

  validateVocabulary: async (annotator: string = 'wordnet', annotatorDepth?: number, includeStructural?: boolean, minDepth?: number, minPurity?: number): Promise<VocabularyValidationResult> => {
    const params: Record<string, string | number | boolean> = { annotator }
    if (annotatorDepth !== undefined) params.annotator_depth = annotatorDepth
    if (minDepth !== undefined) params.min_depth = minDepth
    if (minPurity !== undefined) params.min_purity = minPurity
    if (includeStructural) params.include_structural = true
    const { data } = await client.get('/vocabulary/validate', {
      params,
      timeout: 120000,
    })
    const metrics: ClusterValidationMetrics = {
      nmi: data.metrics.nmi,
      ami: data.metrics.ami,
      ari: data.metrics.ari,
      silhouette: data.metrics.silhouette,
      calinskiHarabasz: data.metrics.calinski_harabasz,
      nClusters: data.metrics.n_clusters,
      noiseFraction: data.metrics.noise_fraction,
      wnLabelledTokens: data.metrics.wn_labelled_tokens,
      wnEvaluatedTokens: data.metrics.wn_evaluated_tokens,
    }
    const clusterAnnotations: ClusterAnnotation[] = data.cluster_annotations.map((a: {
      cluster_id: number; dominant_supersense: string | null; dominant_supersense_pct: number; coverage: number; dominant_path: string[] | null;
    }) => ({
      clusterId: a.cluster_id,
      dominantSupersense: a.dominant_supersense,
      dominantSupersensePct: a.dominant_supersense_pct,
      coverage: a.coverage ?? 0,
      dominantPath: a.dominant_path ?? null,
    }))
    return { metrics, clusterAnnotations }
  },

  getVocabularyPositions: async (
    provider?: string,
    modelName?: string,
    projection?: string,
    embeddingSpace?: string,
    projectionParams?: Record<string, unknown>,
  ): Promise<VocabularyPositions> => {
    const params: Record<string, string> = {}
    if (provider) params.provider_name = provider
    if (modelName) params.model_name = modelName
    if (projection) params.projection = projection
    if (embeddingSpace) params.embedding_space = embeddingSpace
    if (projectionParams) params.projection_params = JSON.stringify(projectionParams)

    const { data } = await client.get('/vocabulary/positions', {
      params,
      timeout: 0,
    })

    return {
      modelName: data.model_name,
      vocabSize: data.vocab_size,
      tokens: data.tokens.map((t: { id: number; text: string; position: number[] }) => ({
        id: t.id,
        text: t.text,
        position: t.position as [number, number, number],
      })),
      isCached: data.is_cached,
      projectionMethod: data.projection_method,
      embeddingSpace: data.embedding_space,
    }
  },

  getProjectionMethods: async (): Promise<ProjectionMethodMeta[]> => {
    const { data } = await client.get('/projections')
    return data
  },

  getEmbeddingSpaces: async (provider?: string): Promise<EmbeddingSpaceMeta[]> => {
    const params: Record<string, string> = {}
    if (provider) params.provider_name = provider
    const { data } = await client.get('/embedding-spaces', { params })
    return data.map((s: {
      key: string; label: string; description: string; available: boolean; requires_forward_pass: boolean
    }) => ({
      key: s.key,
      label: s.label,
      description: s.description,
      available: s.available,
      requiresForwardPass: s.requires_forward_pass,
    }))
  },

  getClusteringMethods: async (): Promise<ClusteringMethodMeta[]> => {
    const { data } = await client.get('/clustering-methods')
    return data
  },
}
