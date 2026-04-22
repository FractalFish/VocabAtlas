import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: process.env.VITE_DOCKER === 'true' || process.env.VITE_API_URL ? true : 'localhost',
    port: 5173,
    watch: {
      // Polling required for HMR inside Docker on Windows (bind-mount fs events don't propagate)
      usePolling: true,
      interval: 300,
    },
    proxy: {
      '/api': {
        target: process.env.VITE_API_URL || 'http://localhost:8000',
        changeOrigin: true,
        // No timeout - UMAP fitting can take a long time
      },
    },
  },
})
