import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const BACKEND_TARGET = 'http://127.0.0.1:8000'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': BACKEND_TARGET,
      '/health': BACKEND_TARGET,
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
  preview: {
    proxy: {
      '/api': BACKEND_TARGET,
      '/health': BACKEND_TARGET,
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
  build: {
    chunkSizeWarningLimit: 900,
    rolldownOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three/')) return 'three-core'
          if (id.includes('@react-three/xr')) return 'r3f-xr'
          if (id.includes('@react-three/')) return 'r3f-scene'
        },
      },
    },
  },
})
