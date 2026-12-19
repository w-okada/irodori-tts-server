import { StreamPlayer } from "./player.js";

const el = (id) => document.getElementById(id);
const load = el("load"),
  speak = el("speak"),
  waitForEnd = el("waitForEnd"),
  text = el("text"),
  audio = el("audio");
const status = el("status"),
  progress = el("progress"),
  timing = el("timing");
const single = new URLSearchParams(location.search).has("single");
const model = el("model");
let manifest,
  worker,
  player,
  url,
  rate,
  usingRef = false,
  state = "off";
let downloads;
let pendingBlocks = null;
const moduleUrls = [];
let voiceId = 0,
  session = 0;

function error(message = "") {
  el("error").textContent = message;
  el("error").hidden = !message;
}

function update(next) {
  state = next;
  const active = ["speaking", "playing", "stopping"].includes(state);
  speak.disabled =
    state === "stopping" ||
    (!active && (state !== "ready" || !text.value.trim()));
  speak.textContent = active ? "■　停止" : "▶　読み上げる";
  speak.classList.toggle("stop", active);
  load.textContent =
    { off: "モデルを読み込む", loading: "中止" }[state] || "モデルを解放";
  load.disabled = !manifest;
  model.disabled = state !== "off";
  waitForEnd.disabled = state === "speaking" || state === "stopping";
  el("count").textContent = text.value.length + " / 1000";
}

function reset() {
  ++session;
  downloads?.abort();
  downloads = null;
  worker?.terminate();
  for (const u of moduleUrls) URL.revokeObjectURL(u);
  moduleUrls.length = 0;
  worker = null;
  player?.close();
  player = null;
  pendingBlocks = null;
  progress.hidden = true;
  status.textContent =
    "読み込み容量 " +
    (
      Object.values(manifest[model.value].sizes).reduce((a, b) => a + b, 0) /
      1e9
    ).toFixed(2) +
    " GB　·　PC 推奨";
  timing.textContent = "48 kHz・モノラル";
  update("off");
}

function voiceMode(enabled) {
  usingRef = enabled;
  el("byText").setAttribute("aria-pressed", !enabled);
  el("byRef").setAttribute("aria-pressed", enabled);
  el("description").hidden = enabled;
  el("reference").hidden = !enabled;
}
el("byText").onclick = () => voiceMode(false);
el("byRef").onclick = () => voiceMode(true);
el("file").onchange = () => ++voiceId;
text.oninput = () => update(state);

function finish() {
  player?.close();
  player = null;
  pendingBlocks = null;
  update("ready");
}

function onMessage({ data }) {
  switch (data.type) {
    case "progress":
      progress.max = data.total;
      progress.value = data.received;
      status.textContent =
        data.received === data.total
          ? "エンジンを初期化中…"
          : "読み込み中　" +
            Math.floor((data.received / data.total) * 100) +
            "%";
      break;
    case "ready":
      progress.hidden = true;
      rate = data.rate;
      status.textContent =
        "準備完了　·　" +
        data.threads +
        " スレッド　·　" +
        rate / 1000 +
        " kHz";
      update("ready");
      break;
    case "audio":
      if (state !== "speaking") break;
      if (pendingBlocks) pendingBlocks.push(data.block);
      else player.push(data.block);
      break;
    case "done": {
      if (state === "stopping") {
        timing.textContent = "停止しました";
        finish();
        break;
      }
      // The worker sends done once, after all sentences have been synthesized.
      if (pendingBlocks) {
        for (const block of pendingBlocks) player.push(block);
        pendingBlocks = null;
      }
      const blob = player.wav();
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(blob);
      audio.src = el("save").href = url;
      el("save").hidden = false;
      timing.textContent =
        "音声 " +
        (data.samples / rate).toFixed(2) +
        " 秒　·　合成 " +
        (data.ms / 1000).toFixed(2) +
        " 秒　·　最初の波形 " +
        Math.round(data.first) +
        " ms";
      update("playing");
      const current = player;
      // The audio clock may stop if the OS has no active output device.
      let previous = Infinity,
        advanced = performance.now();
      const wait = () => {
        if (player !== current) return;
        const left = current.remaining();
        if (left <= 0) return finish();
        if (left < previous) advanced = performance.now();
        previous = left;
        if (performance.now() - advanced > 2000) {
          timing.textContent += "　·　自動再生停止";
          return finish();
        }
        setTimeout(wait, 100);
      };
      wait();
      break;
    }
    case "stopped":
      timing.textContent = "停止しました";
      finish();
      break;
    case "error":
      if (data.fatal) reset();
      else {
        finish();
        timing.textContent = "合成を中断しました";
      }
      error(data.message);
  }
}

// Fetch on the page's connection, including scripts shared by the pthreads.
// A separate Worker connection can fail TLS even after the page has loaded.
async function asset(path, signal) {
  try {
    const response = await fetch(path, { signal });
    if (!response.ok) throw Error("HTTP " + response.status);
    return response;
  } catch (e) {
    throw Error(
      path +
        " の取得に失敗しました (" +
        e.message +
        ")。接続と証明書を確認してください。",
    );
  }
}

function scriptUrl(blob) {
  const u = URL.createObjectURL(blob);
  moduleUrls.push(u);
  return u;
}

load.onclick = async () => {
  error();
  if (state !== "off") return reset();
  progress.hidden = false;
  progress.removeAttribute("value");
  status.textContent = "WebAssembly を準備中…";
  update("loading");
  downloads = new AbortController();
  const { signal } = downloads;
  const id = model.value;
  const { sizes } = manifest[id];
  const threads =
    !single && self.crossOriginIsolated
      ? Math.min(8, navigator.hardwareConcurrency || 1)
      : 1;
  const base = threads > 1 ? "irn-mt" : "irn-st";

  function fail(message) {
    if (signal.aborted) return;
    reset();
    error(message);
  }

  try {
    const entry = await (await asset("worker.js", signal)).blob();
    const glue = await (await asset(base + ".mjs", signal)).blob();
    const binary = await (await asset(base + ".wasm", signal)).arrayBuffer();
    if (signal.aborted) return;
    worker = new Worker(scriptUrl(entry), { type: "module" });
    worker.onmessage = async (event) => {
      if (signal.aborted) return;
      if (event.data.type !== "asset") return onMessage(event);
      const { name } = event.data;
      const port = event.ports[0];
      try {
        if (!Object.hasOwn(sizes, name)) throw Error("Unknown model asset");
        const path = name === "weights.pth" ? name : id + "/" + name;
        const { body } = await asset(path, signal);
        // Transfer the readable stream, not a second ~1.5 GB model buffer.
        if (!signal.aborted) port.postMessage(body, [body]);
      } catch (e) {
        fail(e.message);
      } finally {
        port.close();
      }
    };
    worker.onerror = (e) => fail(e.message || "Wasm を起動できません。");
    worker.postMessage(
      { type: "init", sizes, threads, moduleUrl: scriptUrl(glue), binary },
      [binary],
    );
  } catch (e) {
    fail(e.message);
  }
};

async function reference(file, id) {
  if (!file) throw Error("参照音声を選択してください。");
  if (file.size > 32 * 1024 * 1024)
    throw Error("32 MB 以下の音声を選択してください。");
  const ctx = new OfflineAudioContext(1, 1, 48000);
  const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
  if (buffer.duration < 0.5 || buffer.duration > 15)
    throw Error("参照音声は0.5〜15秒にしてください。");
  const pcm = new Float32Array(buffer.length);
  for (let i = 0; i < buffer.numberOfChannels; ++i) {
    const channel = buffer.getChannelData(i);
    for (let j = 0; j < pcm.length; ++j)
      pcm[j] += channel[j] / buffer.numberOfChannels;
  }
  return { id, pcm, rate: buffer.sampleRate };
}

audio.onplay = () => {
  if (state === "playing") finish();
};
speak.onclick = async () => {
  error();
  if (state === "playing") return finish();
  if (state === "speaking") {
    player.stop();
    worker.postMessage({ type: "stop" });
    timing.textContent = "停止中…";
    update("stopping");
    return;
  }
  if (!el("seed").reportValidity()) return;
  const request = {
    type: "speak",
    text: text.value.trim(),
    seed: el("seed").valueAsNumber,
    caption: usingRef ? "" : el("caption").value.trim(),
    style: el("style").value.trim(),
  };
  const ticket = ++session;
  update("speaking");
  timing.textContent = "合成中…";
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  el("save").hidden = true;
  try {
    player = new StreamPlayer(rate);
    pendingBlocks = waitForEnd.checked ? [] : null;
    if (usingRef) request.ref = await reference(el("file").files[0], voiceId);
    if (ticket !== session) return;
    if (state === "stopping") {
      timing.textContent = "停止しました";
      finish();
      return;
    }
    worker.postMessage(request);
  } catch (e) {
    if (ticket !== session) return;
    finish();
    timing.textContent = "合成を中断しました";
    error(e.message);
  }
};

try {
  const r = await fetch("./manifest.json");
  if (!r.ok)
    throw Error("manifest.json がありません。prepare.py を実行してください。");
  manifest = await r.json();
  for (const [id, data] of Object.entries(manifest))
    model.add(new Option(data.label, id));
  model.onchange = () => {
    const mf = model.value === "meanflow-4-step";
    el("byText").disabled = el("style").disabled = mf;
    el("style").placeholder = mf
      ? "このモデルでは指定できません"
      : "例　ゆっくり、優しく";
    if (mf) el("style").value = "";
    voiceMode(mf);
    reset();
  };
  model.onchange();
} catch (e) {
  status.textContent = "モデル情報を取得できませんでした";
  error(e.message);
}
