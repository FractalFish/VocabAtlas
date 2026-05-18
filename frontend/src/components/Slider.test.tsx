import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { Slider } from './Slider'

describe('Slider', () => {
  it('renders label and current value', () => {
    render(
      <Slider
        min={0}
        max={100}
        step={1}
        value={50}
        onChange={() => {}}
        label="Test Slider"
      />
    )

    expect(screen.getByText('Test Slider')).not.toBeNull()
    expect(screen.getAllByDisplayValue('50').length).toBeGreaterThan(0)
  })

  it('renders min and max labels', () => {
    render(
      <Slider
        min={10}
        max={90}
        step={5}
        value={50}
        onChange={() => {}}
        label="Range"
      />
    )

    expect(screen.getByText('10')).not.toBeNull()
    expect(screen.getByText('90')).not.toBeNull()
  })

  it('renders hint when provided', () => {
    render(
      <Slider
        min={0}
        max={10}
        step={1}
        value={5}
        onChange={() => {}}
        label="With Hint"
        hint="This is a helpful hint"
      />
    )

    expect(screen.getByText('This is a helpful hint')).not.toBeNull()
  })

  it('does not render hint when not provided', () => {
    render(
      <Slider
        min={0}
        max={10}
        step={1}
        value={5}
        onChange={() => {}}
        label="No Hint"
      />
    )

    expect(document.querySelector('.pipeline-hint')).toBeNull()
  })

  it('calls onChange with parsed number when range input changes', () => {
    const onChange = vi.fn()
    render(
      <Slider
        min={0}
        max={100}
        step={1}
        value={50}
        onChange={onChange}
        label="Interactive"
      />
    )

    const input = screen.getByRole('slider')
    fireEvent.change(input, { target: { value: '75' } })

    expect(onChange).toHaveBeenCalledWith(75)
  })

  it('applies formatValue to displayed value', () => {
    render(
      <Slider
        min={0}
        max={1}
        step={0.1}
        value={0.7}
        onChange={() => {}}
        label="Formatted"
        formatValue={(v) => `${(v * 100).toFixed(0)}%`}
      />
    )

    expect(screen.getByText('70%')).not.toBeNull()
  })

  it('applies formatValue to min/max labels', () => {
    render(
      <Slider
        min={0}
        max={1}
        step={0.1}
        value={0.5}
        onChange={() => {}}
        label="Formatted Range"
        formatValue={(v) => `${(v * 100).toFixed(0)}%`}
      />
    )

    expect(screen.getByText('0%')).not.toBeNull()
    expect(screen.getByText('100%')).not.toBeNull()
  })
})
