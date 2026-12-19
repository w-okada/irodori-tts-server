import type { Client } from "../api/client";
import type { Voice } from "../api/types";
import { useT } from "../prefs";

/** ボイスのアイコン (無ければ「画像なし」の枠)。 */
export function Portrait(props: { client: Client; voice: Voice | null; square?: boolean; label?: string }) {
  const t = useT();
  const shape = props.square ? "portrait square" : "portrait";
  if (props.voice?.has_icon) {
    return <img className={shape} src={props.client.iconUrl(props.voice)} alt="" />;
  }
  return <div className={`${shape} empty`}>{props.label ?? t("noPortrait")}</div>;
}

/** 声を決める材料: 参照音声、声の説明文、話し方の説明文。 */
export function VoiceBadges(props: { voice: Voice }) {
  const t = useT();
  const v = props.voice;
  return (
    <span className="badges">
      {v.has_ref ? <span className="pill">{t("badgeRef")}</span> : null}
      {v.voice_caption ? <span className="pill">{t("badgeCaption")}</span> : null}
      {v.style_caption ? <span className="pill">{t("badgeStyle")}</span> : null}
      {!v.has_ref && !v.voice_caption && !v.style_caption ? (
        <span className="pill">{t("badgeEmpty")}</span>
      ) : null}
    </span>
  );
}
