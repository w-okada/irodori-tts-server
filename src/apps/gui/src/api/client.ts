// REST クライアントと /ws/speak。fetch と WebSocket だけを使い、React に依存しない。
import type {
  Codec,
  DataUsage,
  LogLine,
  Info,
  Model,
  ResetReport,
  ResetTarget,
  Settings,
  SpeakMessage,
  SpeakRequest,
  SpeechStats,
  Status,
  Voice,
  VoicePatch,
} from "./types";

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

export interface Endpoint {
  /** 例: http://127.0.0.1:18889 (空文字列: この画面を配信しているサーバ)。 */
  url: string;
  token: string | null;
}

interface TauriInternals {
  invoke: (command: string, args?: Record<string, unknown>) => Promise<unknown>;
}

export function tauri(): TauriInternals | undefined {
  return (window as unknown as { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
}

/** サーバの場所: デスクトップアプリなら同じプロセスのサーバ、URL に ?server= があればそこ、無ければ配信元。 */
export async function findEndpoint(): Promise<Endpoint> {
  const t = tauri();
  if (t) return (await t.invoke("server_endpoint")) as Endpoint;
  const query = new URLSearchParams(location.search);
  return { url: (query.get("server") ?? "").replace(/\/$/, ""), token: query.get("token") };
}

/** 発話の進みを受け取る口。 */
export interface SpeakHandlers {
  onAccepted?: (id: number, sampleRate: number, segments: number) => void;
  onSegment?: (index: number, text: string, samples: number) => void;
  onAudio: (block: Float32Array) => void;
}

export class Client {
  constructor(private endpoint: Endpoint) {}

  /** サーバの場所 (表示用)。 */
  /** API に付けるトークン (無ければ null)。 */
  get token(): string | null {
    return this.endpoint.token;
  }
  get url(): string {
    return this.endpoint.url || location.origin;
  }

  private async request(method: string, path: string, body?: BodyInit, json = true): Promise<Response> {
    const headers: Record<string, string> = {};
    if (this.endpoint.token) headers["Authorization"] = `Bearer ${this.endpoint.token}`;
    if (body !== undefined && json) headers["Content-Type"] = "application/json";
    const response = await fetch(`${this.endpoint.url}/api/v1${path}`, { method, headers, body });
    if (!response.ok) {
      const error = (await response.json().catch(() => null)) as {
        error?: { code: string; message: string };
      } | null;
      throw new ApiError(error?.error?.code ?? "http", error?.error?.message ?? `HTTP ${response.status}`);
    }
    return response;
  }

  private async json<T>(method: string, path: string, body?: unknown): Promise<T> {
    const response = await this.request(method, path, body === undefined ? undefined : JSON.stringify(body));
    return (await response.json()) as T;
  }

  info = () => this.json<Info>("GET", "/info");
  status = () => this.json<Status>("GET", "/status");
  settings = async () => (await this.json<{ settings: Settings }>("GET", "/settings")).settings;
  patchSettings = (patch: Partial<Settings>) =>
    this.json<{ settings: Settings; restart_required: boolean }>("PATCH", "/settings", patch);
  start = () => this.json<Status>("POST", "/engine/start");
  stop = () => this.json<Status>("POST", "/engine/stop");

  models = () => this.json<{ models: Model[]; codec: Codec; fast_decoder: Codec }>("GET", "/models");
  importModel = (path: string, name: string) =>
    this.json<{ model: Model }>("POST", "/models/import", { path, name });
  deleteModel = (id: string) => this.json<unknown>("DELETE", `/models/${id}`);
  setCodec = (path: string) => this.json<{ codec: Codec }>("PUT", "/codec", { path });

  voices = async () => (await this.json<{ voices: Voice[] }>("GET", "/voices")).voices;
  createVoice = async (name: string) =>
    (await this.json<{ voice: Voice }>("POST", "/voices", { name })).voice;
  patchVoice = async (id: string, patch: VoicePatch) =>
    (await this.json<{ voice: Voice }>("PATCH", `/voices/${id}`, patch)).voice;
  deleteVoice = (id: string) => this.json<unknown>("DELETE", `/voices/${id}`);
  setVoiceRef = async (id: string, wav: Blob) =>
    ((await (await this.request("PUT", `/voices/${id}/ref`, wav, false)).json()) as { voice: Voice }).voice;
  removeVoiceRef = async (id: string) =>
    (await this.json<{ voice: Voice }>("DELETE", `/voices/${id}/ref`)).voice;
  voiceRef = async (id: string) => (await this.request("GET", `/voices/${id}/ref`)).blob();

  /** アイコンの URL (img の src に置く。ヘッダーを付けられないので、トークンは URL に入れる)。 */
  iconUrl(voice: Voice): string {
    const token = this.endpoint.token ? `&token=${encodeURIComponent(this.endpoint.token)}` : "";
    return `${this.endpoint.url}/api/v1/voices/${voice.id}/icon?rev=${voice.icon_rev}${token}`;
  }
  setVoiceIcon = async (id: string, image: Blob) =>
    ((await (await this.request("PUT", `/voices/${id}/icon`, image, false)).json()) as { voice: Voice })
      .voice;
  removeVoiceIcon = async (id: string) =>
    (await this.json<{ voice: Voice }>("DELETE", `/voices/${id}/icon`)).voice;

  startDownload = (id: string) => this.json<unknown>("POST", `/downloads/${id}`);
  cancelDownload = (id: string) => this.json<unknown>("DELETE", `/downloads/${id}`);

  logs = (after: number) => this.json<{ lines: LogLine[]; last_seq: number }>("GET", `/logs?after=${after}`);
  data = () => this.json<{ data_dir: string; usage: DataUsage }>("GET", "/data");
  reset = (targets: ResetTarget[]) =>
    this.json<{ reset: ResetReport; usage: DataUsage }>("POST", "/data/reset", { targets, confirm: "reset" });

  cancelAll = () => this.json<{ cancelled: number }>("POST", "/speak/cancel", {});

  /**
   * 発話を 1 つ送り、波形をブロックごとに受け取る。最後まで届くと統計を返す。
   * 戻り値の cancel() で打ち切れる (その場合 promise は ApiError("cancelled") で終わる)。
   */
  speak(request: SpeakRequest, handlers: SpeakHandlers): { done: Promise<SpeechStats>; cancel: () => void } {
    const base = this.endpoint.url || location.origin;
    const token = this.endpoint.token ? `?token=${encodeURIComponent(this.endpoint.token)}` : "";
    const socket = new WebSocket(`${base.replace(/^http/, "ws")}/ws/speak${token}`);
    socket.binaryType = "arraybuffer";
    const done = new Promise<SpeechStats>((resolve, reject) => {
      let settled = false;
      const finish = (f: () => void) => {
        if (!settled) {
          settled = true;
          f();
          socket.close();
        }
      };
      socket.onopen = () => socket.send(JSON.stringify(request));
      socket.onerror = () => finish(() => reject(new ApiError("network", "the connection failed")));
      socket.onclose = () => finish(() => reject(new ApiError("network", "the connection was closed")));
      socket.onmessage = (event: MessageEvent) => {
        if (event.data instanceof ArrayBuffer) {
          handlers.onAudio(new Float32Array(event.data));
          return;
        }
        const message = JSON.parse(event.data as string) as SpeakMessage;
        if (message.type === "accepted")
          handlers.onAccepted?.(message.id, message.sample_rate, message.segments);
        else if (message.type === "segment")
          handlers.onSegment?.(message.index, message.text, message.samples);
        else if (message.type === "done") finish(() => resolve(message.stats));
        else if (message.type === "failed") finish(() => reject(new ApiError(message.code, message.message)));
        else if (message.type === "cancelled") finish(() => reject(new ApiError("cancelled", "cancelled")));
      };
    });
    const cancel = () => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "cancel" }));
      else socket.close();
    };
    return { done, cancel };
  }
}
