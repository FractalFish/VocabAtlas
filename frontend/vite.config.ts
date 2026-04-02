import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // In Docker, use all interfaces; otherwise localhost only
    host: process.env.VITE_DOCKER === 'true' || process.env.VITE_API_URL ? true : 'localhost',
    port: 5173,
    proxy: {
      '/api': {
        // Use VITE_API_URL in Docker, localhost for local dev
        target: process.env.VITE_API_URL || 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
