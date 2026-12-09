import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const wasmArtifact = path.resolve(
  import.meta.dirname,
  "../../target/wasm32-unknown-unknown/release/veroid_edge_core.wasm"
);
const yunetEdgeModel = path.resolve(
  import.meta.dirname,
  "../../models/edge/face_detection_yunet_2023mar.onnx"
);

export default defineConfig({
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    host: "127.0.0.1",
    port: 3020,
  },
  plugins: [
    {
      name: "veroid-wasm-and-edge-onnx-middleware",
      configureServer(server) {
        server.middlewares.use("/wasm/veroid_edge_core.wasm", (_req, res) => {
          res.setHeader("Content-Type", "application/wasm");
          fs.createReadStream(wasmArtifact).pipe(res);
        });
        server.middlewares.use(
          "/models/edge/face_detection_yunet_2023mar.onnx",
          (_req, res) => {
            if (!fs.existsSync(yunetEdgeModel)) {
              res.statusCode = 404;
              res.end("Missing YuNet ONNX");
              return;
            }
            res.setHeader("Content-Type", "application/octet-stream");
            fs.createReadStream(yunetEdgeModel).pipe(res);
          }
        );
      },
      generateBundle() {
        if (fs.existsSync(wasmArtifact)) {
          this.emitFile({
            type: "asset",
            fileName: "wasm/veroid_edge_core.wasm",
            source: fs.readFileSync(wasmArtifact),
          });
        }
      },
    },
  ],
});
