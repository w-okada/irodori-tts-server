// The browser fetches static assets once. Speech requests never leave this worker.
let wasm,
  output,
  ready = false,
  busy = false,
  stop = false,
  voiceId;
const capacity = 48000;
const send = (type, fields = {}) => postMessage({ type, ...fields });

function alloc(bytes) {
  const addr = wasm._malloc(bytes) >>> 0;
  if (!addr) throw Error("Wasm のメモリが不足しています。");
  return addr;
}

function check(n) {
  if (n < 0) throw Error(wasm.UTF8ToString(wasm._last_error()));
  return n;
}

function assetStream(name) {
  return new Promise((resolve, reject) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = ({ data }) => {
      port1.close();
      resolve(data);
    };
    port1.onmessageerror = () =>
      reject(Error(name + " の転送に失敗しました。"));
    postMessage({ type: "asset", name }, [port2]);
  });
}

async function load({ sizes, threads, moduleUrl, binary }) {
  const { default: create } = await import(moduleUrl);
  wasm = await create({
    wasmBinary: new Uint8Array(binary),
    mainScriptUrlOrBlob: moduleUrl,
    // A blob URL has no relative base. Emscripten computes this even with wasmBinary.
    locateFile: (name) => name,
  });
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  let received = 0,
    last = 0,
    model;
  for (const name of [
    "model.irn",
    "tokenizer.json",
    "tokenizer_config.json",
    "weights.pth",
  ]) {
    const length = sizes[name];
    const stream = await assetStream(name);
    // No intermediate ArrayBuffer or virtual filesystem copy for the large checkpoint.
    const direct = name === "model.irn";
    const start = direct ? alloc(length) : 0;
    const target = direct
      ? wasm.HEAPU8.subarray(start, start + length)
      : new Uint8Array(length);
    const reader = stream.getReader();
    let pos = 0;
    while (true) {
      const { done, value } = await reader.read().catch(() => {
        throw Error(
          name +
            " の読み込みが中断されました。接続を確認して再試行してください。",
        );
      });
      if (done) break;
      target.set(value, pos);
      pos += value.length;
      received += value.length;
      if (performance.now() - last > 100) {
        send("progress", { received, total });
        last = performance.now();
      }
    }
    if (pos !== length)
      throw Error(name + " のサイズが一致しません。再変換してください。");
    if (direct) model = start;
    else wasm.FS.writeFile("/" + name, target, { canOwn: true });
  }
  send("progress", { received, total });
  const rate = check(wasm._init_model(model, sizes["model.irn"], threads));
  output = alloc(capacity * 4);
  ready = true;
  send("ready", { rate, threads, heap: wasm.HEAPU8.length });
}

const yieldTurn = () => new Promise((resolve) => setTimeout(resolve, 0));

async function speak({ text, caption, style, seed, ref }) {
  const started = performance.now();
  if (ref && ref.id !== voiceId) {
    const p = alloc(ref.pcm.byteLength);
    try {
      wasm.HEAPF32.set(ref.pcm, p >>> 2);
      check(wasm._set_voice(p, ref.pcm.length, ref.rate));
      voiceId = ref.id;
    } finally {
      wasm._free(p);
    }
  }
  const parts = text
    .match(/[^。！？!?\n]{1,60}[。！？!?]?/gu)
    ?.map((s) => s.trim())
    .filter(Boolean);
  if (!parts?.length) throw Error("読み上げる文章を入力してください。");
  let first = null,
    samples = 0;
  for (const part of parts) {
    await yieldTurn();
    if (stop) break;
    let left = check(
      wasm.ccall(
        "begin_speech",
        "number",
        ["string", "string", "string", "number", "number"],
        [part, caption, style, seed, Number(!!ref)],
      ),
    );
    while (left > 0) {
      await yieldTurn();
      if (stop) break;
      const n = check(wasm._read_audio(output, capacity));
      if (!n || n > left) throw Error("音声の長さが一致しません。");
      const pos = output >>> 2;
      const block = new Float32Array(wasm.HEAPF32.subarray(pos, pos + n));
      if (!block.every(Number.isFinite))
        throw Error("音声に無効な値が含まれています。");
      first ??= performance.now() - started;
      postMessage({ type: "audio", block }, [block.buffer]);
      samples += n;
      left -= n;
    }
    if (stop) break;
  }
  send(stop ? "stopped" : "done", {
    first,
    samples,
    ms: performance.now() - started,
    heap: wasm.HEAPU8.length,
  });
}

self.onmessage = async ({ data }) => {
  if (data.type === "stop") {
    stop = true;
    return;
  }
  if (busy) return;
  busy = true;
  stop = false;
  try {
    if (data.type === "init") await load(data);
    else if (ready) await speak(data);
  } catch (e) {
    console.error(e);
    send("error", {
      message: e.message || String(e),
      fatal: !ready || e instanceof WebAssembly.RuntimeError,
    });
  } finally {
    busy = false;
  }
};
