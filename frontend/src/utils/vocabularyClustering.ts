import { VocabularyPositions, VocabularyToken } from '../types'
import * as THREE from 'three'

export interface VocabularyClusterData {
  centroids: Float32Array  // flattened [x,y,z, x,y,z,...]
  labels: string[]  // cluster labels based on representative tokens
  colors: Float32Array  // cluster colors (RGB per cluster)
  sizes: Float32Array  // token count per cluster — for proportional macro-node radius
  clusterTokenIndices: number[][]  // indices of tokens in each cluster
}

/**
 * Generate a cluster label from representative tokens.
 * Shows up to 3 most central tokens as examples.
 */
function computeClusterLabel(tokens: VocabularyToken[], centroid: [number, number, number], clusterId: number): string {
  if (tokens.length === 0) return `Cluster ${clusterId}`
  
  // Sort tokens by distance to centroid
  const tokensWithDist = tokens.map(token => {
    const dx = token.position[0] - centroid[0]
    const dy = token.position[1] - centroid[1]
    const dz = token.position[2] - centroid[2]
    return { token, dist: dx * dx + dy * dy + dz * dz }
  })
  tokensWithDist.sort((a, b) => a.dist - b.dist)
  
  // Take up to 3 most central tokens as examples
  const examples = tokensWithDist
    .slice(0, Math.min(3, tokensWithDist.length))
    .map(t => t.token.text.trim())
    .filter(text => text.length > 0 && text.length < 15)  // Filter out empty or overly long tokens
  
  if (examples.length === 0) {
    return `Cluster ${clusterId} (${tokens.length} tokens)`
  }
  
  return examples.join(', ')
}

/**
 * Generate a deterministic color for a cluster based on its index.
 * Uses golden ratio to ensure distinct colors.
 */
function clusterColor(index: number): THREE.Color {
  // Golden ratio conjugate for optimal distribution
  const goldenRatio = 0.618033988749895
  const hue = (index * goldenRatio) % 1.0
  const saturation = 0.65 + (index % 3) * 0.1  // Vary saturation slightly
  const lightness = 0.45 + (index % 2) * 0.1   // Vary lightness slightly
  return new THREE.Color().setHSL(hue, saturation, lightness)
}

/**
 * Compute cluster data for vocabulary positions using a fast spatial grid approach.
 * This runs in O(N) time and prevents the main thread from freezing.
 */
export function computeVocabularyClusters(
  vocabularyPositions: VocabularyPositions,
  targetClusters: number = 50
): VocabularyClusterData | null {
  const tokens = vocabularyPositions.tokens
  if (tokens.length === 0) return null
  
  // 1. Find bounding box
  let minX = Infinity, minY = Infinity, minZ = Infinity
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
  
  for (const token of tokens) {
    const [x, y, z] = token.position
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  
  // 2. Determine grid size
  const volume = (maxX - minX) * (maxY - minY) * (maxZ - minZ)
  if (volume === 0) return null
  
  const cellsPerDim = Math.max(1, Math.ceil(Math.cbrt(targetClusters)))
  
  const cellSizeX = (maxX - minX) / cellsPerDim || 1
  const cellSizeY = (maxY - minY) / cellsPerDim || 1
  const cellSizeZ = (maxZ - minZ) / cellsPerDim || 1
  
  // 3. Group tokens by cell
  const clusterMap = new Map<string, { tokens: VocabularyToken[], indices: number[] }>()
  
  for (let i = 0; i < tokens.length; i++) {
    const pos = tokens[i].position
    const cellX = Math.floor((pos[0] - minX) / cellSizeX)
    const cellY = Math.floor((pos[1] - minY) / cellSizeY)
    const cellZ = Math.floor((pos[2] - minZ) / cellSizeZ)
    const key = `${cellX},${cellY},${cellZ}`
    
    let cell = clusterMap.get(key)
    if (!cell) {
      cell = { tokens: [], indices: [] }
      clusterMap.set(key, cell)
    }
    cell.tokens.push(tokens[i])
    cell.indices.push(i)
  }
  
  // 4. Compute centroids and labels for each populated cell
  const centroids: number[] = []
  const clusterLabels: string[] = []
  const clusterColors: number[] = []
  const clusterSizes: number[] = []
  const clusterTokenIndices: number[][] = []

  let clusterId = 0
  for (const cell of clusterMap.values()) {
    if (cell.tokens.length === 0) continue

    // Compute centroid
    let sumX = 0, sumY = 0, sumZ = 0
    for (const token of cell.tokens) {
      sumX += token.position[0]
      sumY += token.position[1]
      sumZ += token.position[2]
    }
    const n = cell.tokens.length
    const centroid: [number, number, number] = [sumX / n, sumY / n, sumZ / n]
    centroids.push(...centroid)
    clusterSizes.push(n)

    // Compute label from representative tokens
    const label = computeClusterLabel(cell.tokens, centroid, clusterId)
    clusterLabels.push(label)

    // Compute color
    const color = clusterColor(clusterId)
    clusterColors.push(color.r, color.g, color.b)

    clusterTokenIndices.push(cell.indices)
    clusterId++
  }

  return {
    centroids: new Float32Array(centroids),
    labels: clusterLabels,
    colors: new Float32Array(clusterColors),
    sizes: new Float32Array(clusterSizes),
    clusterTokenIndices,
  }
}
