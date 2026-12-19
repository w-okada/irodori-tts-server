import { useState } from "react";
import type { Client } from "../api/client";
import type { SpeakRequest } from "../api/types";
import { Dialog } from "../components/Dialog";
import { useT } from "../prefs";

type Lang = "python" | "typescript" | "curl";
const LANGS: { id: Lang; label: string }[] = [
  { id: "python", label: "Python" },
  { id: "typescript", label: "TypeScript" },
  { id: "curl", label: "curl" },
];

/** 発話の指定を、OpenAI と同じ形の口 (POST /v1/audio/speech) の本文にする。 */
function bodyOf(request: SpeakRequest): Record<string, unknown> {
  const body: Record<string, unknown> = { model: "irodori", input: request.text };
  if (request.voice_id) body.voice = request.voice_id;
  if (request.style_caption) body.instructions = request.style_caption;
  if (request.speed != null) body.speed = request.speed;
  body.response_format = "wav";
  return body;
}

/** 本文の各行を、その言語の辞書 / オブジェクトの行にする (JSON の値は Python でも TypeScript でもそのまま書ける)。 */
const fields = (body: Record<string, unknown>, key: (name: string) => string) =>
  Object.entries(body)
    .map(([name, value]) => `    ${key(name)}: ${JSON.stringify(value)},`)
    .join("\n");

function script(lang: Lang, url: string, token: string | null, request: SpeakRequest): string {
  const endpoint = `${url}/v1/audio/speech`;
  const body = bodyOf(request);
  if (lang === "python")
    return `import json
import urllib.request

body = {
${fields(body, (name) => JSON.stringify(name))}
}
request = urllib.request.Request(
    ${JSON.stringify(endpoint)},
    data=json.dumps(body).encode("utf-8"),
    headers={
        "Content-Type": "application/json",${token ? `\n        "Authorization": ${JSON.stringify(`Bearer ${token}`)},` : ""}
    },
)
# 合成できた分から順に届く
with urllib.request.urlopen(request) as response, open("speech.wav", "wb") as out:
    while chunk := response.read(65536):
        out.write(chunk)
`;
  if (lang === "typescript")
    return `import { writeFile } from "node:fs/promises";

const response = await fetch(${JSON.stringify(endpoint)}, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",${token ? `\n    Authorization: ${JSON.stringify(`Bearer ${token}`)},` : ""}
  },
  body: JSON.stringify({
${fields(body, (name) => name).replace(/^/gm, "  ")}
  }),
});
if (!response.ok) throw new Error(await response.text());
await writeFile("speech.wav", new Uint8Array(await response.arrayBuffer()));
`;
  // シェルの '…' の中では ' だけを '\\'' に置き換える
  const quote = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;
  return `curl ${quote(endpoint)} \\
  -H 'Content-Type: application/json' \\${token ? `\n  -H ${quote(`Authorization: Bearer ${token}`)} \\` : ""}
  -d ${quote(JSON.stringify(body, null, 2))} \\
  -o speech.wav
`;
}

/** プレイヤーの音声と同じ発話を、API から行うスクリプト。 */
export function ScriptDialog(props: { client: Client; request: SpeakRequest; onClose: () => void }) {
  const t = useT();
  const [lang, setLang] = useState<Lang>("python");
  const [copied, setCopied] = useState(false);
  const text = script(lang, props.client.url, props.client.token, props.request);
  return (
    <Dialog title={t("script")} onClose={props.onClose}>
      <span className="muted">{t("scriptNote")}</span>
      <div className="row between">
        <div className="row" role="tablist">
          {LANGS.map((l) => (
            <button
              key={l.id}
              role="tab"
              aria-selected={lang === l.id}
              className={lang === l.id ? "primary" : undefined}
              onClick={() => {
                setLang(l.id);
                setCopied(false);
              }}
              data-testid={`script-${l.id}`}
            >
              {l.label}
            </button>
          ))}
        </div>
        <button
          onClick={() => void navigator.clipboard?.writeText(text).then(() => setCopied(true))}
          data-testid="script-copy"
        >
          {copied ? t("copied") : t("copy")}
        </button>
      </div>
      <pre className="script" data-testid="script-text">
        {text}
      </pre>
    </Dialog>
  );
}
