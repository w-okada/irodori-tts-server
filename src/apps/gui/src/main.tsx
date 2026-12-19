import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { tauri } from "./api/client";
import { App } from "./App";
import "./styles.css";

// ウィンドウ (Tauri) の中では、外部へのリンクを OS の既定のブラウザで開く (ブラウザ版はそのまま別タブで開く)
const app = tauri();
if (app) {
  document.addEventListener("click", (e) => {
    const a = e.target instanceof Element ? e.target.closest("a[href]") : null;
    const url = a?.getAttribute("href") ?? "";
    if (!/^https?:\/\//.test(url)) return;
    e.preventDefault();
    void app.invoke("open_url", { url });
  });
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
