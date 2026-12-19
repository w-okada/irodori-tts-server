import type { Download } from "../api/types";
import type { Actions, AppData } from "../App";
import { useT } from "../prefs";
import { gigabytes } from "./ModelsDialog";

/** 取得できる 1 件: 名前、配布元、進み具合、操作。 */
export function DownloadRow(props: { item: Download; data: AppData; actions: Actions }) {
  const t = useT();
  const d = props.item;
  const { client } = props.data;
  const busy = d.state === "downloading" || d.state === "installing";
  const label = {
    none: t("dlNone"),
    downloading: t("dlDownloading"),
    installing: t("dlInstalling"),
    failed: t("dlFailed"),
    cancelled: t("dlCancelled"),
    installed: t("dlInstalled"),
  }[d.state];
  return (
    <li data-testid={`download-${d.id}`} data-state={d.state}>
      <div className="grow stack tight">
        <div>
          <strong>{d.name}</strong>{" "}
          <span className="muted small">
            <a href={d.url} target="_blank" rel="noopener noreferrer">
              {d.repo}
            </a>{" "}
            / {t("license")}: {d.license}
          </span>
        </div>
        <div className="muted small num">
          {label}
          {busy || d.state === "cancelled" || d.state === "failed"
            ? ` ${gigabytes(d.done_bytes)} / ${gigabytes(d.total_bytes)}`
            : ` (${gigabytes(d.total_bytes)})`}
        </div>
        {busy ? <progress value={d.done_bytes} max={d.total_bytes} /> : null}
        {d.state === "failed" && d.error ? <div className="danger small">{d.error}</div> : null}
      </div>
      {busy ? (
        <button
          disabled={d.state === "installing"}
          onClick={() => void props.actions.run(() => client.cancelDownload(d.id))}
        >
          {t("cancel")}
        </button>
      ) : d.state !== "installed" ? (
        <button onClick={() => void props.actions.run(() => client.startDownload(d.id))}>
          {d.state === "failed" ? t("retry") : d.state === "cancelled" ? t("resume") : t("download")}
        </button>
      ) : null}
    </li>
  );
}

/**
 * 必要なファイル (codec と、最初のモデル) がそろっていない間だけ出すカード。
 * 最初の起動ではサーバが自動で取得を始めるので、ここには進み具合が出る。
 */
export function DownloadsCard({ data, actions }: { data: AppData; actions: Actions }) {
  const t = useT();
  const { status, models, codec, fastDecoder } = data;
  const needed = status.downloads.filter(
    (d) =>
      d.kind !== "runtime" &&
      (d.state === "downloading" ||
        d.state === "installing" ||
        d.state === "failed" ||
        (d.default &&
          d.state !== "installed" &&
          (d.kind === "codec" ? !codec.present && !fastDecoder.present : models.length === 0))),
  );
  if (needed.length === 0) return null;
  const active = needed.some((d) => d.state === "downloading" || d.state === "installing");
  return (
    <section className="card" data-testid="downloads">
      <h2>{active ? t("downloads") : t("downloadsMissing")}</h2>
      <p className="muted">{t("downloadsNote")}</p>
      <ul className="list">
        {needed.map((d) => (
          <DownloadRow key={d.id} item={d} data={data} actions={actions} />
        ))}
      </ul>
    </section>
  );
}
