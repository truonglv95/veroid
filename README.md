# VeroID — Enterprise Biometric eKYC, Web Face OTP & Pluggable PAD Platform

Nền tảng định danh điện tử (eKYC), xác thực giao dịch **Web Face OTP** và chống giả mạo sinh trắc học chuẩn Tài chính - Ngân hàng (Thông tư 50/2024/TT-NHNN).

## Toolchain & Thư Viện Nền Tảng (2026 Modern Stack)

| Tầng | Công cụ / Thư viện | Phiên bản |
| :--- | :--- | :--- |
| **Web Workspace & Runtime** | `Bun` Workspace + `Oxlint` | `bun 1.4.5` · `oxlint ^1.97.0` |
| **TypeScript Compiler (Rust)** | `tsrs` (TypeScript 7 Rust Port) | `7.1.0-rc.1` |
| **Web Bundler & Test** | `Vite 8` (Rolldown Native) + `Vitest 5` | `vite ^8.4.2` · `vitest ^5.1.2` |
| **Rust Core & Gateway** | **Rust Edition 2024** (`resolver = "3"`) | `rustc 1.98+` · `axum 0.8.9` · `tokio 1.54.1` · `tower-http 0.7.1` · `reqwest 0.13.5` |
| **Rust Cryptography** | RustCrypto 2026 Unified | `aes-gcm 0.11.1` · `hmac 0.13.0` · `sha2 0.11.3` · `base64 0.23.1` · `rand 0.10.4` |
| **Python AI Engine** | PEP 621 / 735 `pyproject.toml` (`uv` / `ruff` / `pytest`) | `python >=3.12` · `fastapi >=0.165` · `pydantic >=2.14` · `onnxruntime >=1.32` · `qdrant-client >=1.20` |

## Kiến Trúc Monorepo

- `crates/veroid-protocol`: Giao thức chia sẻ 100% giữa Client WASM và Rust Gateway (AES-256-GCM AAD theo `session_id`, HMAC-SHA256, Flash Chromatic Challenge Nonce).
- `crates/veroid-edge-core`: Lõi xử lý ảnh & State Machine viết bằng **Rust Edition 2024** biên dịch ra **WebAssembly** (`~95 KB gzip`) cho Web SDK và C-FFI/UniFFI cho iOS/Android.
- `packages/web-sdk-types` & `packages/web-sdk` (`@veroid/web-sdk`): SDK nhúng dạng **Web Components (`<veroid-ekyc>` với Shadow DOM)** đóng gói bằng **Vite 8 (Rolldown)** chỉ `~6.6 KB gzip` (ESM) / `~6.3 KB gzip` (UMD).
- `services/api-gateway`: Tầng cổng bảo mật bằng **Rust (`axum`)** — quản lý phiên, chống phát lại (single-use anti-replay), giải mã envelope từ WASM và cấp **JWS Attestation Token**.
- `services/ai-engine`: Cụm AI Microservices bằng **Python** với kiến trúc **Zero-SDK-Lock-in `PluggablePadRouter`** (`in_house_only`, `oem_ibeta_l2`, `shadow_eval`).
- `apps/demo-playground`: Trang thử nghiệm trực quan chạy trên **Vite 8**.

## Khởi Chạy & Kiểm Thử (Bun + Cargo)

```bash
# 1. Cài đặt dependencies & build trọn bộ (Rust WASM + tsrs .d.ts + Vite 8 SDK & Demo)
bun install
bun run build

# 2. Chạy toàn bộ bộ kiểm thử (Oxlint + tsrs + Vitest 5 + Cargo Test + Python AI Test)
bun run test

# 3. Chạy kiểm thử tích hợp End-to-End (WASM -> Rust Gateway -> Python AI Engine)
bun run test:e2e

# 4. Bật môi trường Dev trực quan với Webcam, Model ONNX thật & Admin Portal
bun run dev:ai        # Terminal 1: FastAPI + ONNX Runtime 1.32 + Qdrant (:8090)
bun run dev:gateway   # Terminal 2: Rust Axum E2EE + SQLite WAL/Redis Gateway (:8080)
bun run dev:demo      # Terminal 3: Vite 8 Client SDK Playground (http://127.0.0.1:3020)
bun run dev:admin     # Terminal 4: Vite 8 Risk & Manual Review Portal (http://127.0.0.1:3030)
```
