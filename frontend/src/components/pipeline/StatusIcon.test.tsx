import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { StatusIcon } from './StatusIcon'

describe('StatusIcon', () => {
  it('renders checkmark SVG when status is complete', () => {
    render(<StatusIcon status="complete" stepId={0} />)

    const svg = document.querySelector('svg')
    expect(svg).not.toBeNull()
    // Checkmark path: "M3 8l3.5 3.5L13 5"
    const path = svg?.querySelector('path')
    expect(path).not.toBeNull()
    expect(path?.getAttribute('d')).toBe('M3 8l3.5 3.5L13 5')
  })

  it('renders X SVG when status is error', () => {
    render(<StatusIcon status="error" stepId={0} />)

    const svg = document.querySelector('svg')
    expect(svg).not.toBeNull()
    // X is rendered as two <line> elements
    const lines = svg?.querySelectorAll('line')
    expect(lines).toHaveLength(2)
  })

  it('renders step number (stepId + 1) when status is pending', () => {
    render(<StatusIcon status="pending" stepId={0} />)

    expect(screen.getByText('1')).not.toBeNull()
  })

  it('renders step number (stepId + 1) when status is pending for step 2', () => {
    render(<StatusIcon status="pending" stepId={2} />)

    expect(screen.getByText('3')).not.toBeNull()
  })

  it('renders step number (stepId + 1) when status is active', () => {
    render(<StatusIcon status="active" stepId={1} />)

    expect(screen.getByText('2')).not.toBeNull()
  })
})
