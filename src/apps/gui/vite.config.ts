import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// 開発時 (pnpm dev) は、API と WebSocket を動いている irodori-server (既定 127.0.0.1:18889) へ中継する。
// ビルド結果 (dist/) は相対パスだけを使うので、irodori-server の --web-dir でも Tauri でもそのまま開ける。
const server = process.env.IRODORI_SERVER ?? "http://127.0.0.1:18889";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "dist", target: "es2022", sourcemap: false },
  server: {
    host: "127.0.0.1",
    port: 5174,
    proxy: {
      "/api": { target: server, changeOrigin: true },
      "/ws": { target: server, ws: true, changeOrigin: true },
    },
  },
});
