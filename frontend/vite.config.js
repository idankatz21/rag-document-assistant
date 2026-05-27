import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/upload':    'http://localhost:8000',
      '/ask':       { target: 'http://localhost:8000', changeOrigin: false },
      '/health':    'http://localhost:8000',
      '/documents': 'http://localhost:8000',
      '/eval':      'http://localhost:8000',
    },
  },
})
