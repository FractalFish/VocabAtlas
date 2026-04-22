import { VocabularyPositions, VocabularyToken } from '../types'
import * as THREE from 'three'
import { VocabularyClusterData } from './vocabularyClustering'
import { api } from '../services/api'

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
  // Noise cluster (-1) is grey
  if (index === -1) return new THREE.Color(0x555555)

  // Golden ratio conjugate for optimal distribution
  const goldenRatio = 0.618033988749895
  const hue = (index * goldenRatio) % 1.0
  const saturation = 0.65 + (index % 3) * 0.1  // Vary saturation slightly
  const lightness = 0.45 + (index % 2) * 0.1   // Vary lightness slightly
  return new THREE.Color().setHSL(hue, saturation, lightness)
}

/**
 * Fetches density-based clusters from the backend HDBSCAN algorithm and processes
 * them into the VocabularyClusterData format expected by the LOD renderer.
 */
export async function computeHDBSCANClusters(
  vocabularyPositions: VocabularyPositions,
  minClusterSize: number = 50,
  minSamples: number = 15
): Promise<VocabularyClusterData | null> {
  const tokens = vocabularyPositions.tokens
  if (tokens.length === 0) return null

  // 1. Extract just the 3D coordinates to send to the backend
  const coordinates = tokens.map(t => t.position)

  // 2. Call the HDBSCAN clustering endpoint using the shared api client
  console.log(`Sending ${coordinates.length} positions to backend HDBSCAN...`)
  let data: { labels: number[]; num_clusters: number }
  try {
    data = await api.cluster(coordinates, minClusterSize, minSamples)
  } catch (err) {
    console.error("HDBSCAN Clustering failed:", err)
    return null
  }

  const labels: number[] = data.labels
  const numClusters: number = data.num_clusters

  // 3. Group tokens by their new HDBSCAN label
  // HDBSCAN labels are 0 to N-1, with -1 representing noise points
  const clusterMap = new Map<number, { tokens: VocabularyToken[], indices: number[] }>()

  for (let i = 0; i < tokens.length; i++) {
    const label = labels[i]
    // Optional: We can skip noise points (-1) so they don't form a macro-node,
    // but usually it's helpful to see where the noise is or just hide it.
    // We will skip rendering a centroid for noise.
    if (label === -1) continue

    let cell = clusterMap.get(label)
    if (!cell) {
      cell = { tokens: [], indices: [] }
      clusterMap.set(label, cell)
    }
    cell.tokens.push(tokens[i])
    cell.indices.push(i)
  }

  // 4. Compute centroids, labels, and colors for each HDBSCAN cluster
  const centroids: number[] = []
  const clusterLabels: string[] = []
  const clusterColors: number[] = []
  const clusterTokenIndices: number[][] = []

  // Ensure clusters are processed in order
  for (let clusterId = 0; clusterId < numClusters; clusterId++) {
    const cell = clusterMap.get(clusterId)
    if (!cell || cell.tokens.length === 0) continue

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

    // Compute semantic label
    const label = computeClusterLabel(cell.tokens, centroid, clusterId)
    clusterLabels.push(label)

    // Compute color
    const color = clusterColor(clusterId)
    clusterColors.push(color.r, color.g, color.b)

    clusterTokenIndices.push(cell.indices)
  }

  console.log(`HDBSCAN computed ${numClusters} macro-nodes.`)

  return {
    centroids: new Float32Array(centroids),
    labels: clusterLabels,
    colors: new Float32Array(clusterColors),
    clusterTokenIndices,
  }
}
