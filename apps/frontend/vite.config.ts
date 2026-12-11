import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vitest/config'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
   css: { postcss: {} },
  server: {
    port: 5173,
    // In dev, forward /api/* to the FastAPI backend (apps/api) so the browser
    // sees a single origin and we avoid CORS problems.
    proxy: {
      // Match uvicorn's IPv4 bind address; on some Windows setups `localhost`
      // resolves to ::1 while the API listens only on 127.0.0.1.
      '/api': 'http://127.0.0.1:8000',
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
  },
})
