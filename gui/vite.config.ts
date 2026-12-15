import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    babel({ presets: [reactCompilerPreset()] })
  ],
  // Added to make sure we see changes in front-end as soon as we save them
  server: {
    host: true, // Equivalent to --host 0.0.0.0
    port: 5173,
    watch: {
      usePolling: true, // Forces Vite to check for file changes periodically
    },
  },
})
