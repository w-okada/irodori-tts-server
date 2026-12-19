import { useEffect, useRef, useState } from "react";
import type { Actions, AppData } from "../App";
import { Dialog } from "../components/Dialog";
import { Tip } from "../components/Tip";
import { useT } from "../prefs";
import { DownloadRow } from "./Downloads";

/** 詳細設定: バックエンド、スレッド数、長さの上限、文章を分ける長さ、話速。 */
const BACKEND_LABELS: Record<string, string> = {
  cpu: "CPU",
  cuda: "GPU (NVIDIA CUDA)",
  dx: "GPU (Direct3D 12)",
  metal: "GPU (Metal)",
};
const backendLabel = (name: string) => BACKEND_LABELS[name] ?? name;

export function AdvancedDialog(props: { data: AppData; actions: Actions; onClose: () => void }) {
  const t = useT();
  const { client, info, settings, status } = props.data;
  const [backend, setBackend] = useState(settings.backend);
  const [decoder, setDecoder] = useState(settings.decoder);
  const [threads, setThreads] = useState(String(settings.threads));
  const [maxSeconds, setMaxSeconds] = useState(String(settings.max_seconds));
  const [segment, setSegment] = useState(String(settings.segment_max_chars));
  const [speed, setSpeed] = useState(settings.speed);
  const [note, setNote] = useState<string | null>(null);
  const running = status.state === "ready" || status.state === "loading";
  // ほかの OS 向けのバックエンドは出さない (選んであるものは残す)
  const backends = info.backends.filter((b) => b.this_os !== false || b.name === settings.backend);
  const unavailable = backends.filter((b) => !b.available);
  // Linux の CUDA が頼る NVIDIA のライブラリ (同梱していない)。CUDA が使えないか、取得に手を付けてあれば出す
  const runtime = status.downloads.find((d) => d.kind === "runtime");
  const cuda = info.backends.find((b) => b.name === "cuda");
  const showRuntime = runtime && (runtime.state !== "none" || cuda?.available === false);
  // 高品質版のデコーダ (48 kHz。追加で取得する)。取得 (か登録) してあるときだけ選べる
  const hq = status.downloads.find((d) => d.id === "codec");
  const hqReady = props.data.codec.present;
  const fastReady = props.data.fastDecoder.present;
  // 取得が済んだら、使えるバックエンドを読み直す (再起動なしで CUDA が選べるようになる)
  const runtimeState = useRef(runtime?.state);
  const { run } = props.actions;
  useEffect(() => {
    if (runtime?.state === "installed" && runtimeState.current !== "installed") void run(async () => {});
    runtimeState.current = runtime?.state;
  }, [runtime?.state, run]);

  const apply = () =>
    props.actions.run(async () => {
      const result = await client.patchSettings({
        backend,
        decoder,
        threads: Math.max(0, Math.floor(Number(threads)) || 0),
        max_seconds: Math.max(0, Number(maxSeconds) || 0),
        segment_max_chars: Math.floor(Number(segment)) || 60,
        speed,
      });
      // エンジンを作り直す設定は、動いている間ならその場で読み込み直す
      if (result.restart_required && running) {
        await client.start();
        setNote(t("appliedRestart"));
      } else setNote(result.restart_required ? t("appliedNextStart") : t("applied"));
    });

  return (
    <Dialog title={t("advancedSettings")} onClose={props.onClose}>
      <label className="field">
        <span>{t("backend")}</span>
        <select value={backend} onChange={(e) => setBackend(e.target.value)}>
          {backends.map((b) => (
            <option key={b.name} value={b.name} disabled={!b.available}>
              {backendLabel(b.name)}
              {b.available ? "" : ` (${t("unavailable")})`}
            </option>
          ))}
        </select>
      </label>
      {unavailable.length > 0 ? (
        <details className="notice">
          <summary>{t("unavailableBackends")}</summary>
          <dl className="info">
            {unavailable.map((b) => (
              <div key={b.name} style={{ display: "contents" }}>
                <dt>{backendLabel(b.name)}</dt>
                <dd>{b.reason}</dd>
              </div>
            ))}
          </dl>
        </details>
      ) : null}
      {showRuntime ? (
        <div className="stack tight" data-testid="cuda-runtime">
          <p className="muted small">{t("cudaRuntimeNote")}</p>
          <ul className="list">
            <DownloadRow item={runtime} data={props.data} actions={props.actions} />
          </ul>
        </div>
      ) : null}
      <label className="field">
        <span>{t("decoder")}</span>
        <select
          value={decoder}
          onChange={(e) => setDecoder(e.target.value as typeof decoder)}
          data-testid="decoder"
        >
          <option value="fast" disabled={!fastReady && decoder !== "fast"}>
            {t("decoderFast")}
            {fastReady ? "" : ` (${t("decoderMissing")})`}
          </option>
          <option value="standard" disabled={!hqReady && decoder !== "standard"}>
            {t("decoderStandard")}
            {hqReady ? "" : ` (${t("decoderMissing")})`}
          </option>
        </select>
      </label>
      {hq ? (
        <div className="stack tight" data-testid="hq-decoder">
          <p className="muted small">{t("decoderNote")}</p>
          {hqReady ? null : (
            <ul className="list">
              <DownloadRow item={hq} data={props.data} actions={props.actions} />
            </ul>
          )}
        </div>
      ) : null}
      <label className="field">
        <span>{t("threads")}</span>
        <input type="number" min={0} max={256} value={threads} onChange={(e) => setThreads(e.target.value)} />
      </label>
      <label className="field">
        <span>{t("maxSeconds")}</span>
        <input
          type="number"
          min={0}
          max={120}
          value={maxSeconds}
          onChange={(e) => setMaxSeconds(e.target.value)}
        />
      </label>
      <label className="field">
        <span>{t("segmentMaxChars")}</span>
        <input
          type="number"
          min={10}
          max={300}
          value={segment}
          onChange={(e) => setSegment(e.target.value)}
        />
      </label>
      <div className="field">
        <span className="head">
          <span className="row-label">
            <span>{t("speechSpeed")}</span>
            <Tip tip={t("speechSpeedHelp")} className="row-mark">
              <span aria-hidden="true">i</span>
            </Tip>
          </span>
          <span className="value">× {speed.toFixed(2)}</span>
        </span>
        <input
          type="range"
          aria-label={t("speechSpeed")}
          min={0.5}
          max={2}
          step={0.05}
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
          data-testid="settings-speed"
        />
      </div>
      <div className="row">
        <button className="primary" onClick={() => void apply()} data-testid="apply-advanced">
          {t("apply")}
        </button>
        {note ? <span className="muted">{note}</span> : null}
      </div>
    </Dialog>
  );
}

/** サーバ情報: 版、場所、データの置き場、動いているエンジン。 */
export function ServerInfoDialog(props: { data: AppData; onClose: () => void }) {
  const t = useT();
  const { client, info, status } = props.data;
  const e = status.engine;
  return (
    <Dialog title={t("serverInfo")} onClose={props.onClose}>
      <dl className="info" data-testid="server-info">
        <dt>{t("version")}</dt>
        <dd>
          {info.name} {info.version} (API {info.api})
        </dd>
        <dt>{t("serverAddress")}</dt>
        <dd>{client.url}</dd>
        <dt>{t("dataDir")}</dt>
        <dd>{info.data_dir}</dd>
        <dt>{t("backends")}</dt>
        <dd>
          {info.backends
            .filter((b) => b.available)
            .map((b) => b.name)
            .join(", ")}
        </dd>
        <dt>{t("engine")}</dt>
        <dd>
          {e
            ? `${e.model_id} / ${e.backend} / ${e.model_kind} ${e.steps} step / ${e.threads} threads / ${e.sample_rate} Hz`
            : "—"}
        </dd>
        <dt>{t("loadTime")}</dt>
        <dd className="num">{e ? `${(e.load_ms / 1000).toFixed(1)} s` : "—"}</dd>
        <dt>{t("voicesLoaded")}</dt>
        <dd className="num">{status.voices_loaded}</dd>
      </dl>
    </Dialog>
  );
}
