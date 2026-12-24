import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      // A real page at /buddhism/, so it has its own title and sharing preview
      input: { main: 'index.html', buddhism: 'buddhism/index.html' },
    },
  },
})
