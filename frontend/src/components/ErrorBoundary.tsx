import { Component, ReactNode } from 'react'

interface Props {
  children: ReactNode
  fallback?: ReactNode
}

interface State {
  hasError: boolean
  error: Error | null
}

/**
 * Error boundary for catching React rendering errors.
 * Particularly important for R3F Canvas which can crash on WebGL errors.
 */
export class ErrorBoundary extends Component<Props, State> {
  constructor(props: Props) {
    super(props)
    this.state = { hasError: false, error: null }
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error }
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo): void {
    // Log error for debugging - in production, send to error tracking service
    console.error('ErrorBoundary caught error:', error, errorInfo)
  }

  render(): ReactNode {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback
      }
      
      return (
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            height: '100%',
            padding: '2rem',
            backgroundColor: '#1a1a1a',
            color: '#fff',
          }}
          role="alert"
          aria-live="assertive"
        >
          <h2 style={{ marginBottom: '1rem', color: '#ff6b6b' }}>
            Visualization Error
          </h2>
          <p style={{ marginBottom: '1rem', color: '#888' }}>
            Something went wrong with the 3D visualization.
          </p>
          <button
            onClick={() => this.setState({ hasError: false, error: null })}
            style={{
              padding: '0.5rem 1rem',
              backgroundColor: '#4ecdc4',
              color: '#000',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer',
            }}
          >
            Try Again
          </button>
          {this.state.error && (
            <details style={{ marginTop: '1rem', color: '#666' }}>
              <summary style={{ cursor: 'pointer' }}>Error Details</summary>
              <pre style={{ fontSize: '0.8rem', whiteSpace: 'pre-wrap' }}>
                {this.state.error.message}
              </pre>
            </details>
          )}
        </div>
      )
    }

    return this.props.children
  }
}

export default ErrorBoundary
