import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: process.env.VITE_DOCKER === 'true' ? true : 'localhost', // Use all interfaces in Docker, localhost otherwise
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VITE_API_URL || 'http://localhost:8000', // Default to local backend; override via VITE_API_URL for Docker
        changeOrigin: true,
      },
    },
  },
})
