import { useState } from "react";
import type { Actions, AppData } from "../App";
import { Tip } from "../components/Tip";
import { useT } from "../prefs";
import type { Speech } from "../speech";
import { ScriptDialog } from "./ScriptDialog";

/** モデルの選択と、エンジンの開始 / 停止。 */
export function ModelCard(props: { data: AppData; actions: Actions; onManage: () => void }) {
  const t = useT();
  const { client, status, settings, models, codec, fastDecoder } = props.data;
  const running = status.state === "ready" || status.state === "loading";
  const stateLabel = {
    stopped: t("stateStopped"),
    loading: t("stateLoading"),
    ready: t("stateReady"),
    error: t("stateError"),
  }[status.state];
  // 丸印の色。緑: 準備完了、黄: 準備中、グレー: 停止中、赤: エラー
  const stateDot = { stopped: "idle", loading: "wait", ready: "ok", error: "error" }[status.state];
  const downloading = status.downloads.some((d) => d.state === "downloading" || d.state === "installing");
  const missing = !settings.model_id
    ? t("needModel")
    : !codec.present && !fastDecoder.present
      ? t("needCodec")
      : null;
  // 取得中なら、手で登録する案内ではなく、待つ案内を出す
  const cannotStart = missing && downloading ? t("waitingDownload") : missing;

  const model = models.find((m) => m.id === settings.model_id) ?? null;

  return (
    <section className="card" data-testid="model-card">
      <div className="row between">
        <h2>{t("model")}</h2>
        <div className="row">
          {status.engine ? (
            <>
              <span className="pill" data-testid="backend">
                {status.engine.backend}
              </span>
              <span className="pill" data-testid="decoder-badge">
                {status.engine.decoder === "fast" ? t("badgeFast") : t("badgeHq")}
              </span>
            </>
          ) : null}
        </div>
      </div>
      <div className="row between">
        <div className="grow" data-testid="selected-model">
          {model ? <strong>{model.name}</strong> : <span className="muted">{t("modelNotSelected")}</span>}
        </div>
        <button onClick={props.onManage} data-testid="open-models">
          {t("manageModels")}
        </button>
      </div>
      <div className="row">
        <button
          className="primary"
          data-active={running}
          disabled={cannotStart !== null}
          onClick={() => void props.actions.run(() => client.start())}
          data-testid="start"
        >
          {t("start")}
        </button>
        <button
          className="primary"
          data-active={!running}
          onClick={() => void props.actions.run(() => client.stop())}
          data-testid="stop"
        >
          {t("stop")}
        </button>
        <span className="row tight" data-testid="engine-state">
          <span className="dot" data-state={stateDot} />
          {stateLabel}
        </span>
      </div>
      {cannotStart ? <p className="notice">{cannotStart}</p> : null}
      {status.state === "loading" ? <p className="muted">{t("loadingDetail")}</p> : null}
      {status.state === "error" && status.error ? <p className="notice error">{status.error}</p> : null}
    </section>
  );
}

/** 読み上げる文章と、読み上げの開始 / 打ち切り。 */
export function TextCard({ data, speech }: { data: AppData; speech: Speech }) {
  const t = useT();
  const { status, settings, voices } = data;
  const [text, setText] = useState(t("sampleText"));
  const [adjust, setAdjust] = useState(false);
  const [style, setStyle] = useState("");
  const [split, setSplit] = useState(true);
  const [speed, setSpeed] = useState(1);
  const voice = voices.find((v) => v.id === settings.voice_id) ?? null;
  const ready = status.state === "ready" || status.state === "loading";
  return (
    <section className="card" data-testid="text-card">
      <div className="row between">
        <h2>{t("speakText")}</h2>
        {status.queued > 0 ? <span className="pill">{t("queued", { n: status.queued })}</span> : null}
      </div>
      <textarea
        className="speak-text"
        placeholder={t("speakTextPlaceholder")}
        value={text}
        onChange={(e) => setText(e.target.value)}
        data-testid="speak-text"
      />
      <div className="row">
        <label className="check">
          <input
            type="checkbox"
            checked={split}
            onChange={(e) => setSplit(e.target.checked)}
            data-testid="adjust-split"
          />
          {t("splitByPunctuation")}
        </label>
        <Tip tip={t("splitByPunctuationHelp")} className="row-mark">
          <span aria-hidden="true">i</span>
        </Tip>
      </div>
      <label className="check">
        <input
          type="checkbox"
          checked={adjust}
          onChange={(e) => {
            // 開いたときは、ボイスの既定から始める
            if (e.target.checked) {
              setStyle(voice?.style_caption ?? "");
              setSpeed(settings.speed);
            }
            setAdjust(e.target.checked);
          }}
          data-testid="adjust"
        />
        {t("adjustSpeech")}
      </label>
      {adjust ? (
        <div className="stack" data-testid="adjust-panel">
          <div className="field">
            <span className="row-label">
              <span>{t("styleCaptionOnce")}</span>
              <Tip tip={t("styleCaptionOnceHelp")} className="row-mark">
                <span aria-hidden="true">i</span>
              </Tip>
            </span>
            <input
              type="text"
              aria-label={t("styleCaptionOnce")}
              placeholder={t("stylePlaceholder")}
              value={style}
              onChange={(e) => setStyle(e.target.value)}
              data-testid="adjust-style"
            />
          </div>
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
              data-testid="adjust-speed"
            />
          </div>
        </div>
      ) : null}
      <div className="row">
        <button
          className="primary"
          disabled={!ready || !voice || !text.trim()}
          onClick={() =>
            // 長さの倍率は常に 1 (以前の版で保存された倍率があっても使わない)
            void speech.speak({
              text,
              voice_id: voice?.id,
              duration_scale: 1,
              split,
              ...(adjust ? { style_caption: style, speed } : {}),
            })
          }
          data-testid="speak"
        >
          {t("speak")}
        </button>
        <button
          disabled={!speech.speaking && !speech.playing}
          onClick={speech.stop}
          data-testid="stop-speech"
        >
          {t("stopSpeech")}
        </button>
      </div>
      {!voice ? (
        <p className="notice" data-testid="need-voice">
          {voices.length === 0 ? t("addVoicePrompt") : t("selectVoicePrompt")}
        </p>
      ) : null}
      {!ready ? <p className="muted">{t("needEngine")}</p> : null}
      {speech.speaking && speech.progress ? (
        <p className="muted">
          {t("synthesizing", { current: speech.progress.current, total: speech.progress.segments })}{" "}
          {speech.progress.text}
        </p>
      ) : null}
    </section>
  );
}

/** 最後に合成した音声の再生と保存。 */
export function PlayerCard({ data, speech }: { data: AppData; speech: Speech }) {
  const t = useT();
  const [script, setScript] = useState(false);
  const save = () => {
    if (!speech.wavUrl) return;
    const a = document.createElement("a");
    a.href = speech.wavUrl;
    a.download = "irodori.wav";
    a.click();
  };
  return (
    <section className="card" data-testid="player-card">
      <div className="row between">
        <h2>{t("player")}</h2>
        <div className="row">
          <button disabled={!speech.wavUrl} onClick={save} data-testid="save">
            {t("saveWav")}
          </button>
          <button disabled={!speech.request} onClick={() => setScript(true)} data-testid="show-script">
            {t("showScript")}
          </button>
        </div>
      </div>
      {speech.wavUrl ? (
        <audio src={speech.wavUrl} controls data-testid="audio" />
      ) : (
        <p className="muted">{speech.speaking || speech.playing ? t("playerStreaming") : t("playerEmpty")}</p>
      )}
      {script && speech.request ? (
        <ScriptDialog client={data.client} request={speech.request} onClose={() => setScript(false)} />
      ) : null}
    </section>
  );
}
