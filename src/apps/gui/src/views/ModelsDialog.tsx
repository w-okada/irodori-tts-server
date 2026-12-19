import { useState } from "react";
import { tauri } from "../api/client";
import type { Actions, AppData } from "../App";
import { Dialog } from "../components/Dialog";
import { useT } from "../prefs";
import { DownloadRow } from "./Downloads";

export function gigabytes(bytes: number): string {
  return bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(2)} GB` : `${(bytes / 2 ** 20).toFixed(1)} MB`;
}

/** デスクトップアプリではファイルを選ぶ窓を開く。ブラウザではパスを入力する。 */
async function pickFile(extension: string): Promise<string | null> {
  const app = tauri();
  return app ? ((await app.invoke("pick_file", { extension })) as string | null) : null;
}

/** モデルの取り込み・削除と、codec の登録。 */
export function ModelsDialog(props: { data: AppData; actions: Actions; onClose: () => void }) {
  const t = useT();
  const { client, models, codec, status, settings } = props.data;
  const running = status.state === "ready" || status.state === "loading";
  const select = (id: string) =>
    props.actions.run(async () => {
      await client.patchSettings({ model_id: id || null });
      // 動いている間に替えたら、新しいモデルで読み込み直す
      if (running && id) await client.start();
    });
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [codecPath, setCodecPath] = useState("");
  const [busy, setBusy] = useState(false);
  const desktop = tauri() !== undefined;

  const work = async (action: () => Promise<unknown>) => {
    setBusy(true);
    const ok = await props.actions.run(action);
    setBusy(false);
    return ok;
  };

  return (
    <Dialog title={t("manageModels")} onClose={props.onClose}>
      <label className="field">
        <span>{t("modelToUse")}</span>
        <select
          value={settings.model_id ?? ""}
          onChange={(e) => void select(e.target.value)}
          data-testid="model-select"
        >
          <option value="">{t("modelNotSelected")}</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name} ({m.kind} {m.steps} step)
            </option>
          ))}
        </select>
      </label>

      <div className="stack tight">
        <h3>{t("codecHq")}</h3>
        <p className="muted">
          {codec.present ? t("codecPresent", { size: gigabytes(codec.file_bytes) }) : t("codecMissing")}
        </p>
        <div className="row">
          <input
            type="text"
            className="grow"
            placeholder={t("codecPathPlaceholder")}
            value={codecPath}
            onChange={(e) => setCodecPath(e.target.value)}
          />
          {desktop ? (
            <button onClick={async () => setCodecPath((await pickFile("pth")) ?? codecPath)}>
              {t("browse")}
            </button>
          ) : null}
          <button
            disabled={busy || !codecPath.trim()}
            onClick={async () => (await work(() => client.setCodec(codecPath.trim()))) && setCodecPath("")}
          >
            {codec.present ? t("replace") : t("register")}
          </button>
        </div>
      </div>

      <div className="stack tight">
        <h3>{t("models")}</h3>
        {models.length === 0 ? <p className="muted">{t("noModels")}</p> : null}
        <ul className="list">
          {models.map((m) => (
            <li key={m.id}>
              <div>
                <strong>{m.name}</strong>
                <div className="muted small num">
                  {m.kind} {m.steps} step / {gigabytes(m.file_bytes)}
                </div>
              </div>
              <button
                disabled={busy || status.engine?.model_id === m.id}
                title={status.engine?.model_id === m.id ? t("modelInUse") : ""}
                onClick={() =>
                  confirm(t("confirmDeleteModel", { name: m.name })) &&
                  void work(() => client.deleteModel(m.id))
                }
              >
                {t("delete")}
              </button>
            </li>
          ))}
        </ul>
      </div>

      <div className="stack tight">
        <h3>{t("downloadable")}</h3>
        <p className="muted">{t("downloadableNote")}</p>
        <ul className="list" data-testid="catalog">
          {status.downloads
            .filter((d) => d.kind !== "runtime")
            .map((d) => (
              <DownloadRow key={d.id} item={d} data={props.data} actions={props.actions} />
            ))}
        </ul>
      </div>

      <div className="stack tight">
        <h3>{t("importModel")}</h3>
        <p className="muted">{t("importModelNote")}</p>
        <div className="row">
          <input
            type="text"
            className="grow"
            placeholder={t("modelPathPlaceholder")}
            value={path}
            onChange={(e) => setPath(e.target.value)}
          />
          {desktop ? (
            <button onClick={async () => setPath((await pickFile("safetensors")) ?? path)}>
              {t("browse")}
            </button>
          ) : null}
        </div>
        <div className="row">
          <input
            type="text"
            className="grow"
            placeholder={t("name")}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <button
            disabled={busy || !path.trim() || !name.trim()}
            onClick={async () => {
              if (await work(() => client.importModel(path.trim(), name.trim()))) {
                setPath("");
                setName("");
              }
            }}
          >
            {busy ? t("importing") : t("import")}
          </button>
        </div>
      </div>
    </Dialog>
  );
}
