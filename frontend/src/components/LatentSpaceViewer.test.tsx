import { render, screen, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import LatentSpaceViewer from './LatentSpaceViewer'
import { useStore } from '../hooks/useStore'

// Mock react-three/fiber Canvas to avoid WebGL in tests
vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => <div data-testid="r3f-canvas">{children}</div>,
  useThree: () => ({ camera: { position: { set: vi.fn() } } }),
  useFrame: () => {},
}))

// Mock drei components
vi.mock('@react-three/drei', () => ({
  OrbitControls: () => null,
  Html: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  PerformanceMonitor: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}))

// Mock child components that depend on stores/context
vi.mock('./LODPointCloud', () => ({ LODPointCloud: () => null }))
vi.mock('./ChunkedLODPointCloud', () => ({ ChunkedLODPointCloud: () => null }))
vi.mock('./TrajectoryPath', () => ({ TrajectoryPath: () => null }))

describe('LatentSpaceViewer', () => {
  beforeEach(() => {
    // Reset store to a known state before each test
    useStore.setState({
      vocabularyPositions: {
        tokens: [
          { id: 1, text: 'test', position: [0, 0, 0] },
        ],
        embeddingSpace: 'input_embeddings',
        modelName: 'test-model',
      },
      visualizationParams: {
        nodeSize: 0.03,
        linkThickness: 2,
        textOpacity: 1.0,
        labelFadeDistance: 30,
        lodDistances: [0, 10, 25, 50],
        vocabSpread: 1.0,
        showTopKAlternatives: true,
        showTopKOnInteractionOnly: false,
        pointOpacity: 1.0,
        connectionOpacity: 1.0,
      },
      sceneParams: {
        autoRotate: false,
        autoRotateSpeed: 1.0,
        showAxes: true,
        showGrid: true,
        backgroundColor: '#1a1a1a',
        ambientIntensity: 0.5,
        fov: 50,
      },
      trajectory: {
        steps: [],
        isGenerating: false,
        currentStep: -1,
        prompt: '',
      },
      embeddings: [],
      clusterResult: null,
      selectedClusterIds: [],
      hoveredVocabTokenId: null,
      selectedVocabTokenIds: [],
      vocabularyLoading: false,
      cameraFocusTarget: null,
      cameraFocusBounds: null,
      refocusRequestId: 0,
    })
  })

  it('renders without crashing and does not show ErrorBoundary fallback', async () => {
    render(<LatentSpaceViewer />)
    
    // Wait for any async initialization
    await waitFor(() => {
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    // The canvas wrapper should be present
    expect(screen.getByTestId('r3f-canvas')).toBeInTheDocument()

    // Ensure no error boundary fallback was triggered
    expect(screen.queryByText(/Visualization Error/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/Something went wrong/i)).not.toBeInTheDocument()
  })

  it('renders with trajectory steps and vocabSpread > 1 without ReferenceError', async () => {
    useStore.setState({
      trajectory: {
        steps: [
          {
            step: 0,
            token: { id: 1, text: 'hello', logit: 0, probability: 0.5 },
            position3d: [1, 2, 3],
            topKTokens: [],
            entropy: 1.0,
            embedding: [],
          },
        ],
        isGenerating: false,
        currentStep: 0,
        prompt: 'hello',
      },
      visualizationParams: {
        nodeSize: 0.03,
        linkThickness: 2,
        textOpacity: 1.0,
        labelFadeDistance: 30,
        lodDistances: [0, 10, 25, 50],
        vocabSpread: 2.5,  // non-default spread that previously caused focus issues
        showTopKAlternatives: true,
        showTopKOnInteractionOnly: false,
        pointOpacity: 1.0,
        connectionOpacity: 1.0,
      },
    })

    render(<LatentSpaceViewer />)

    await waitFor(() => {
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    expect(screen.getByTestId('r3f-canvas')).toBeInTheDocument()
    expect(screen.queryByText(/Visualization Error/i)).not.toBeInTheDocument()
  })
})
