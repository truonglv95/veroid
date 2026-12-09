import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  build: {
    outDir: "dist",
    emptyOutDir: false,
    sourcemap: true,
    lib: {
      entry: resolve(import.meta.dirname, "src/index.ts"),
      name: "VeroIDSDK",
      formats: ["es", "umd"],
      fileName: (format) =>
        format === "es" ? "veroid-web-sdk.js" : "veroid-web-sdk.umd.cjs",
    },
    rollupOptions: {
      external: ["onnxruntime-web"],
      output: {
        globals: {
          "onnxruntime-web": "ort",
        },
      },
    },
  },
});
