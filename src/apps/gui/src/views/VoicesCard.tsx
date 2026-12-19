import { useEffect, useRef, useState } from "react";
import type { Voice } from "../api/types";
import type { Actions, AppData } from "../App";
import { Dialog } from "../components/Dialog";
import { Portrait, VoiceBadges } from "../components/Portrait";
import { Tip } from "../components/Tip";
import { useT } from "../prefs";
import { useSpeech } from "../speech";

const IMAGES = "image/png,image/jpeg,image/webp,image/gif";
const WAVS = ".wav,audio/wav,audio/x-wav";

const newSeed = () => Math.floor(Math.random() * 2 ** 32);

/** ボイスの追加: 名前と、声の決め方 (参照音声か、声の説明文) を選ぶ。どちらも、追加する前に聞いて確かめられる。 */
function AddDialog(props: { data: AppData; actions: Actions; onClose: () => void }) {
  const t = useT();
  const { client, status } = props.data;
  const [name, setName] = useState("");
  const [mode, setMode] = useState<"ref" | "caption">("ref");
  const [ref, setRef] = useState<File | null>(null);
  const [refUrl, setRefUrl] = useState<string | null>(null);
  const [caption, setCaption] = useState("");
  const [seed, setSeed] = useState(String(newSeed()));
  const [sample, setSample] = useState(t("sampleSentence"));
  const [icon, setIcon] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  // サンプルは鳴らさずに合成して、できあがりをプレイヤーで聞く
  const speech = useSpeech(client, props.actions.fail, { silent: true });
  // いまプレイヤーにあるサンプルを作ったときの入力 (入力を変えたら、作り直すまで登録に使わない)
  const [sampleOf, setSampleOf] = useState("");

  // 選んだ参照音声を、その場で聞けるようにする
  useEffect(() => {
    if (!ref) {
      setRefUrl(null);
      return;
    }
    const url = URL.createObjectURL(ref);
    setRefUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [ref]);

  const seedValue = Math.max(0, Math.floor(Number(seed)) || 0);
  const engineReady = status.state === "ready";
  const captionOk = !status.engine || status.engine.has_voice_caption;
  const complete = name.trim() !== "" && (mode === "ref" ? ref !== null : caption.trim() !== "");
  const sampleKey = JSON.stringify([caption.trim(), seedValue, sample]);
  // プレイヤーにあるサンプルが、いまの入力で作ったものか
  const sampleFresh = speech.wav !== null && sampleOf === sampleKey;

  // 入力中の説明文と種で、サンプル文の音声を作る (保存はしない。話し方と長さは既定のまま)
  const trySample = () => {
    setSampleOf(sampleKey);
    return speech.speak({
      text: sample,
      voice_caption: caption.trim(),
      style_caption: "",
      seed: seedValue,
      duration_scale: 1,
      split: false,
    });
  };

  /** as: 説明文モードでの登録のしかた。"generated" は、プレイヤーにあるサンプルの音声を参照音声として登録する。 */
  const add = async (as: "caption" | "generated" = "caption") => {
    const generated = mode === "caption" && as === "generated" ? speech.wav : null;
    setBusy(true);
    speech.stop();
    const ok = await props.actions.run(async () => {
      const voice = await client.createVoice(name.trim());
      // 作った声をすぐ選ぶ。このあとの登録に失敗しても、声そのものは残る
      await client.patchSettings({ voice_id: voice.id });
      if (mode === "ref" && ref) await client.setVoiceRef(voice.id, ref);
      if (generated) await client.setVoiceRef(voice.id, generated);
      else if (mode === "caption")
        await client.patchVoice(voice.id, {
          voice_caption: caption.trim(),
          settings: { duration_scale: 1, seed: seedValue, prefer_caption: false },
        });
      if (icon) await client.setVoiceIcon(voice.id, icon);
    });
    setBusy(false);
    if (ok) props.onClose();
    else await props.actions.reload().catch(() => undefined);
  };

  return (
    <Dialog title={t("addVoice")} onClose={props.onClose}>
      <label className="field">
        <span>{t("name")}</span>
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          data-testid="new-voice-name"
        />
      </label>

      <div className="field">
        <span>{t("voiceSourceChoose")}</span>
        <div className="segmented">
          <button data-active={mode === "ref"} onClick={() => setMode("ref")} data-testid="mode-ref">
            {t("badgeRef")}
          </button>
          <button
            data-active={mode === "caption"}
            onClick={() => setMode("caption")}
            data-testid="mode-caption"
          >
            {t("voiceCaption")}
          </button>
        </div>
      </div>

      {mode === "ref" ? (
        <div className="field">
          <span>{t("refAudio")}</span>
          <span className="muted small">{t("refAudioHelp")}</span>
          <input
            type="file"
            accept={WAVS}
            onChange={(e) => setRef(e.target.files?.[0] ?? null)}
            data-testid="new-voice-ref"
          />
          {refUrl ? <audio src={refUrl} controls data-testid="ref-preview" /> : null}
        </div>
      ) : (
        <>
          <label className="field">
            <span>{t("voiceCaption")}</span>
            <span className="muted small">{t("voiceCaptionNewHelp")}</span>
            <textarea
              placeholder={t("voiceCaptionPlaceholder")}
              value={caption}
              onChange={(e) => setCaption(e.target.value)}
              data-testid="new-voice-caption"
            />
          </label>
          <div className="field">
            <span>{t("seedForVoice")}</span>
            <span className="muted small">{t("seedForVoiceHelp")}</span>
            <div className="row">
              <input
                type="number"
                className="grow"
                min={0}
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                data-testid="new-voice-seed"
              />
              <button onClick={() => setSeed(String(newSeed()))}>{t("seedChange")}</button>
            </div>
          </div>
          <div className="field">
            <span>{t("sampleSentenceLabel")}</span>
            <div className="row">
              <input
                type="text"
                className="grow"
                value={sample}
                onChange={(e) => setSample(e.target.value)}
                data-testid="sample-text"
              />
              <button
                disabled={!engineReady || !captionOk || !caption.trim() || !sample.trim() || speech.speaking}
                onClick={() => void trySample()}
                data-testid="sample-speak"
              >
                {speech.speaking ? t("sampleSpeaking") : t("sampleGenerate")}
              </button>
            </div>
            {!engineReady ? <span className="muted small">{t("sampleNeedsEngine")}</span> : null}
            {engineReady && !captionOk ? (
              <span className="danger small">{t("captionsUnsupported")}</span>
            ) : null}
            {/* 生成できたら、そのまま再生する */}
            {speech.wavUrl ? (
              <audio src={speech.wavUrl} controls autoPlay data-testid="sample-audio" />
            ) : null}
            {speech.wavUrl && !sampleFresh && !speech.speaking ? (
              <span className="muted small">{t("sampleStale")}</span>
            ) : null}
          </div>
        </>
      )}

      <label className="field">
        <span>{t("iconOptional")}</span>
        <input
          type="file"
          accept={IMAGES}
          onChange={(e) => setIcon(e.target.files?.[0] ?? null)}
          data-testid="new-voice-icon"
        />
      </label>
      <div className="row">
        {mode === "ref" ? (
          <button
            className="primary"
            disabled={busy || !complete}
            onClick={() => void add()}
            data-testid="new-voice-add"
          >
            {t("add")}
          </button>
        ) : (
          <>
            <button
              className="primary"
              disabled={busy || !complete}
              onClick={() => void add("caption")}
              data-testid="new-voice-add"
            >
              {t("addAsCaption")}
            </button>
            <button
              className="primary"
              disabled={busy || !complete || !sampleFresh || speech.speaking}
              onClick={() => void add("generated")}
              data-testid="new-voice-add-generated"
            >
              {t("addAsGeneratedRef")}
            </button>
            <Tip
              tip={
                <>
                  {t("addAsCaptionHelp")}
                  <br />
                  <br />
                  {t("addAsGeneratedRefHelp")}
                </>
              }
              className="row-mark"
            >
              <span aria-hidden="true">i</span>
            </Tip>
          </>
        )}
      </div>
      {!complete ? <span className="muted small">{t("addVoiceNeeds")}</span> : null}
      {mode === "caption" && complete && !sampleFresh ? (
        <span className="muted small">{t("addGeneratedNeedsSample")}</span>
      ) : null}
    </Dialog>
  );
}

/**
 * 選んでいるボイスの編集。声そのものを決めるもの (参照音声 / 声の説明文 / 乱数の種) は、追加のときに決めたまま変えられない
 * (変えると別の声になるので、別のボイスとして追加する)。変えられるのは、名前、アイコン、話し方の説明文の既定。
 */
function EditDialog(props: { voice: Voice; data: AppData; actions: Actions; onClose: () => void }) {
  const t = useT();
  const { voice, actions } = props;
  const { client } = props.data;
  const engine = props.data.status.engine;
  const [name, setName] = useState(voice.name);
  const [styleCaption, setStyleCaption] = useState(voice.style_caption);
  const [preview, setPreview] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const iconFile = useRef<HTMLInputElement>(null);
  const byRef = voice.has_ref && !(voice.settings.prefer_caption && voice.voice_caption !== "");

  // 参照音声は、開いたときに読み込んでプレイヤーに入れる (トークンが要るので、URL を直接は渡せない)
  useEffect(() => {
    if (!byRef) return;
    let url: string | null = null;
    let closed = false;
    client
      .voiceRef(voice.id)
      .then((blob) => {
        if (closed) return;
        url = URL.createObjectURL(blob);
        setPreview(url);
      })
      .catch(actions.fail);
    return () => {
      closed = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [byRef, client, voice.id, voice.ref_rev, actions.fail]);

  const dirty = name !== voice.name || styleCaption !== voice.style_caption;

  const save = () =>
    actions.run(() =>
      client.patchVoice(voice.id, {
        name,
        style_caption: styleCaption,
        // 長さの倍率は 1 に固定 (画面からは変えない)
        settings: { ...voice.settings, duration_scale: 1 },
      }),
    );

  return (
    <Dialog title={t("editVoice")} onClose={props.onClose}>
      <div className="field">
        <span className="row-label">
          <span>{t("voiceId")}</span>
          <Tip tip={t("voiceIdHelp")} className="row-mark">
            <span aria-hidden="true">i</span>
          </Tip>
        </span>
        <div className="row">
          <code className="grow" data-testid="voice-id">
            {voice.id}
          </code>
          <button
            onClick={() => void navigator.clipboard?.writeText(voice.id).then(() => setCopied(true))}
            data-testid="voice-id-copy"
          >
            {copied ? t("copied") : t("copy")}
          </button>
        </div>
      </div>
      <div className="edit-row">
        <div className="stack tight">
          <Portrait client={client} voice={voice} />
          <input
            ref={iconFile}
            type="file"
            accept={IMAGES}
            hidden
            onChange={(e) => {
              const picked = e.target.files?.[0];
              e.target.value = "";
              if (picked) void actions.run(() => client.setVoiceIcon(voice.id, picked));
            }}
            data-testid="icon-file"
          />
          <button onClick={() => iconFile.current?.click()}>{t("changeIcon")}</button>
          {voice.has_icon ? (
            <button onClick={() => void actions.run(() => client.removeVoiceIcon(voice.id))}>
              {t("removeIcon")}
            </button>
          ) : null}
        </div>
        <div className="stack">
          <label className="field">
            <span>{t("name")}</span>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
          </label>

          <div className="field" data-testid="voice-source">
            {byRef ? (
              <>
                <span className="head">
                  <span>{t("badgeRef")}</span>
                  <span className="muted num">
                    {voice.ref_seconds.toFixed(1)} s / {voice.ref_sample_rate} Hz / {voice.ref_channels} ch
                  </span>
                </span>
                {preview ? <audio src={preview} controls data-testid="ref-player" /> : null}
              </>
            ) : voice.voice_caption ? (
              <dl className="info">
                <dt>{t("voiceCaption")}</dt>
                <dd>{voice.voice_caption}</dd>
                <dt>{t("seed")}</dt>
                <dd className="num">{voice.settings.seed ?? t("seedRandom")}</dd>
              </dl>
            ) : (
              <span className="muted">{t("badgeEmpty")}</span>
            )}
          </div>

          <div className="field">
            <span className="row-label">
              <span>{t("styleCaptionDefault")}</span>
              <Tip tip={t("styleCaptionHelp")} className="row-mark" testId="tip-style">
                <span aria-hidden="true">i</span>
              </Tip>
            </span>
            <textarea
              aria-label={t("styleCaptionDefault")}
              placeholder={t("styleCaptionPlaceholder")}
              value={styleCaption}
              onChange={(e) => setStyleCaption(e.target.value)}
            />
          </div>
          {engine && !engine.has_style_caption ? <p className="notice">{t("captionsUnsupported")}</p> : null}
        </div>
      </div>
      <div className="row between">
        <button className="primary" disabled={!dirty || !name.trim()} onClick={() => void save()}>
          {t("save")}
        </button>
        <button
          className="danger"
          onClick={async () => {
            if (!confirm(t("confirmDeleteVoice", { name: voice.name }))) return;
            const next = props.data.voices.find((v) => v.id !== voice.id);
            const deleted = await actions.run(async () => {
              await client.deleteVoice(voice.id);
              // 選んでいたボイスを消したので、残りの先頭を選ぶ
              if (next) await client.patchSettings({ voice_id: next.id });
            });
            if (deleted) props.onClose();
          }}
        >
          {t("deleteVoice")}
        </button>
      </div>
    </Dialog>
  );
}

/** ボイスの一覧。タイルを押すと、読み上げに使うボイスになる。 */
export function VoicesCard({ data, actions }: { data: AppData; actions: Actions }) {
  const t = useT();
  const { client, voices, settings } = data;
  const [dialog, setDialog] = useState<"add" | "edit" | null>(null);
  const selected = voices.find((v) => v.id === settings.voice_id) ?? null;
  const select = (id: string) => void actions.run(() => client.patchSettings({ voice_id: id }));
  return (
    <section className="card" data-testid="voices">
      <div className="row between">
        <h2>{t("voices")}</h2>
        <div className="row">
          <button onClick={() => setDialog("add")} data-testid="add-voice">
            {t("addVoice")}
          </button>
          <button disabled={!selected} onClick={() => setDialog("edit")} data-testid="edit-voice">
            {t("editVoice")}
          </button>
        </div>
      </div>
      {voices.length === 0 ? (
        <p className="notice" data-testid="no-voices">
          {t("addVoicePrompt")}
        </p>
      ) : null}
      <div className="slots">
        {voices.map((v) => (
          <button
            key={v.id}
            className="slot"
            data-active={selected?.id === v.id}
            onClick={() => select(v.id)}
            title={v.name}
          >
            <Portrait client={client} voice={v} />
            <span className="slot-name">{v.name}</span>
            <VoiceBadges voice={v} />
          </button>
        ))}
      </div>
      {dialog === "add" ? <AddDialog data={data} actions={actions} onClose={() => setDialog(null)} /> : null}
      {dialog === "edit" && selected ? (
        <EditDialog
          key={`${selected.id}:${selected.ref_rev}`}
          voice={selected}
          data={data}
          actions={actions}
          onClose={() => setDialog(null)}
        />
      ) : null}
    </section>
  );
}
