import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(
  new URL(".", import.meta.url)
);

export default defineConfig({
  plugins: [react()],
  base: "./",

  build: {
    outDir: "dist",
    emptyOutDir: true,

    rollupOptions: {
      input: {
        sidepanel: resolve(
          root,
          "src/sidepanel/index.html"
        ),

        background: resolve(
          root,
          "src/background/service-worker.js"
        ),
      },

      output: {
        entryFileNames: "[name].js",
        chunkFileNames: "assets/[name]-[hash].js",
        assetFileNames: "assets/[name]-[hash][extname]",
      },
    },
  },

  worker: {
    format: "es",
  },
});