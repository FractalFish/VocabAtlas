import { VocabularyPositions, VocabularyToken } from '../types'
import { dbscan, positionsToPoints } from './clustering'
import * as THREE from 'three'

export interface VocabularyClusterData {
  centroids: Float32Array  // flattened [x,y,z, x,y,z,...]
  labels: string[]  // cluster labels (e.g., "fruits", "animals")
  colors: Float32Array  // cluster colors (RGB per cluster)
  clusterTokenIndices: number[][]  // indices of tokens in each cluster
}

/**
 * Simple semantic categorization of token text.
 * Returns a category string based on heuristics.
 */
function categorizeToken(text: string): string {
  // Check if token is a number
  if (/^\d+$/.test(text)) return 'numbers'
  // Check if token is punctuation
  if (/^[.,!?;:()[\]{}"']+$/.test(text)) return 'punctuation'
  // Check if token is a single character (likely a letter)
  if (text.length === 1 && /[a-zA-Z]/.test(text)) return 'letters'
  // Check if token contains digits (alphanumeric)
  if (/\d/.test(text)) return 'alphanumeric'
  // Check if token is uppercase (acronym?)
  if (text === text.toUpperCase() && text.length > 1) return 'acronyms'
  // Check if token is a common stopword (simplified)
  const stopwords = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'this', 'that', 'these', 'those']
  if (stopwords.includes(text.toLowerCase())) return 'stopwords'
  // Default to 'words'
  return 'words'
}

/**
 * Compute dominant category for a cluster based on token texts.
 */
function computeClusterLabel(tokens: VocabularyToken[]): string {
  const categoryCounts = new Map<string, number>()
  
  for (const token of tokens) {
    const category = categorizeToken(token.text)
    categoryCounts.set(category, (categoryCounts.get(category) || 0) + 1)
  }
  
  // Find most common category
  let maxCount = 0
  let dominantCategory = 'mixed'
  for (const [category, count] of categoryCounts) {
    if (count > maxCount) {
      maxCount = count
      dominantCategory = category
    }
  }
  
  // If dominant category is 'words', we could further细分 by first letter or length, but keep simple
  return dominantCategory
}

/**
 * Generate a color for a cluster based on its label hash.
 */
function clusterColor(label: string, index: number): THREE.Color {
  // Use a simple hash to generate distinct colors
  const hash = label.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0) + index * 137
  const hue = (hash % 360) / 360
  const saturation = 0.7
  const lightness = 0.5
  return new THREE.Color().setHSL(hue, saturation, lightness)
}

/**
 * Compute cluster data for vocabulary positions.
 */
export function computeVocabularyClusters(
  vocabularyPositions: VocabularyPositions,
  eps?: number,
  minSamples: number = 5
): VocabularyClusterData | null {
  const tokens = vocabularyPositions.tokens
  if (tokens.length === 0) return null
  
  // Convert positions to points
  const points = positionsToPoints(
    new Float32Array(tokens.flatMap(t => t.position)),
    tokens.length
  )
  
  // Compute epsilon if not provided
  const computedEps = eps ?? Math.max(0.5, Math.log(points.length) * 0.1)
  
  // Run DBSCAN
  const labels = dbscan(points, computedEps, minSamples)
  
  // Group tokens by cluster
  const clusterMap = new Map<number, VocabularyToken[]>()
  const clusterIndices = new Map<number, number[]>()
  
  for (let i = 0; i < labels.length; i++) {
    const label = labels[i]
    if (label === -1) continue  // noise
    
    if (!clusterMap.has(label)) {
      clusterMap.set(label, [])
      clusterIndices.set(label, [])
    }
    clusterMap.get(label)!.push(tokens[i])
    clusterIndices.get(label)!.push(i)
  }
  
  // Compute centroids and labels
  const centroids: number[] = []
  const clusterLabels: string[] = []
  const clusterColors: number[] = []
  const clusterTokenIndices: number[][] = []
  
  // Sort cluster IDs for consistent ordering
  const sortedIds = Array.from(clusterMap.keys()).sort((a, b) => a - b)
  
  for (const clusterId of sortedIds) {
    const clusterTokens = clusterMap.get(clusterId)!
    const indices = clusterIndices.get(clusterId)!
    
    // Compute centroid
    let sumX = 0, sumY = 0, sumZ = 0
    for (const token of clusterTokens) {
      sumX += token.position[0]
      sumY += token.position[1]
      sumZ += token.position[2]
    }
    const n = clusterTokens.length
    centroids.push(sumX / n, sumY / n, sumZ / n)
    
    // Compute label
    const label = computeClusterLabel(clusterTokens)
    clusterLabels.push(label)
    
    // Compute color
    const color = clusterColor(label, clusterId)
    clusterColors.push(color.r, color.g, color.b)
    
    clusterTokenIndices.push(indices)
  }
  
  return {
    centroids: new Float32Array(centroids),
    labels: clusterLabels,
    colors: new Float32Array(clusterColors),
    clusterTokenIndices,
  }
}