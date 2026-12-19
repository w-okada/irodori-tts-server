import type { AppData } from "../App";
import { Portrait, VoiceBadges } from "../components/Portrait";
import { useT } from "../prefs";
import type { Speech } from "../speech";

/** 選んでいるボイスの大きいアイコンと、名前・説明文。 */
export function PortraitCard({ data }: { data: AppData }) {
  const t = useT();
  const voice = data.voices.find((v) => v.id === data.settings.voice_id) ?? null;
  return (
    <section className="card portrait-card" data-testid="portrait-card">
      <Portrait client={data.client} voice={voice} square label={voice ? undefined : t("voiceNotSelected")} />
      <div className="stack tight">
        <h2>{voice ? voice.name : t("voiceNotSelected")}</h2>
        {voice ? (
          <VoiceBadges voice={voice} />
        ) : (
          <p className="muted">{data.voices.length === 0 ? t("addVoicePrompt") : t("selectVoicePrompt")}</p>
        )}
        {voice?.voice_caption ? (
          <p className="caption">
            <span className="muted">{t("voiceCaption")}: </span>
            {voice.voice_caption}
          </p>
        ) : null}
        {voice?.style_caption ? (
          <p className="caption">
            <span className="muted">{t("styleCaption")}: </span>
            {voice.style_caption}
          </p>
        ) : null}
      </div>
    </section>
  );
}

function Metric(props: { label: string; value: string; title?: string }) {
  return (
    <div className="metric" title={props.title}>
      <div className="label">{props.label}</div>
      <div className="value">{props.value}</div>
    </div>
  );
}

/** 最後の発話の所要時間。 */
export function PerformanceCard({ speech }: { speech: Speech }) {
  const t = useT();
  const s = speech.stats;
  const ms = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${v.toFixed(0)} ms`);
  return (
    <section className="card" data-testid="performance">
      <h2>{t("performance")}</h2>
      <div className="metrics two-rows">
        <Metric label={t("firstAudio")} value={ms(speech.firstSound)} title={t("firstAudioTip")} />
        <Metric label={t("totalTime")} value={ms(s?.total_ms)} title={t("totalTimeTip")} />
        <Metric
          label={t("speed")}
          value={s && s.total_ms > 0 ? `${((s.seconds * 1000) / s.total_ms).toFixed(1)}x` : "—"}
          title={t("speedTip")}
        />
        <Metric label={t("audioLength")} value={s ? `${s.seconds.toFixed(2)} s` : "—"} />
        <Metric label={t("voicePrep")} value={ms(s?.voice_ms)} title={t("voicePrepTip")} />
        <Metric label={t("segments")} value={s ? String(s.segments) : "—"} />
      </div>
      {s ? (
        <p className="muted small num" data-testid="stats-line">
          {t("seed")}: {s.seed} / {t("queueWait")}: {ms(s.queue_ms)}
        </p>
      ) : (
        <p className="muted small">{t("noStatsYet")}</p>
      )}
      {s && s.ignored.length > 0 ? (
        <p className="notice">{t("ignoredConditions", { list: s.ignored.join(", ") })}</p>
      ) : null}
    </section>
  );
}
