import { useEffect, useRef, useState } from "react";
import type { DataUsage, LogLine, ResetReport, ResetTarget } from "../api/types";
import type { Key } from "../i18n";
import type { Actions, AppData } from "../App";
import { Dialog } from "../components/Dialog";
import { Tip } from "../components/Tip";
import { useT } from "../prefs";
import { gigabytes } from "./ModelsDialog";

function clock(unixMs: number): string {
  return new Date(unixMs).toLocaleTimeString([], { hour12: false });
}

/** サーバの動作の記録。開いている間、1 秒ごとに続きを読む。 */
export function LogsDialog(props: { data: AppData; onClose: () => void }) {
  const t = useT();
  const { client } = props.data;
  const [lines, setLines] = useState<LogLine[]>([]);
  const box = useRef<HTMLPreElement>(null);
  useEffect(() => {
    let after = 0;
    let stopped = false;
    let timer: number | undefined;
    const read = async () => {
      try {
        const result = await client.logs(after);
        if (stopped) return;
        after = result.last_seq;
        if (result.lines.length > 0) setLines((old) => [...old, ...result.lines].slice(-1000));
      } catch {
        // 次の回でまた読む
      }
      if (!stopped) timer = window.setTimeout(read, 1000);
    };
    void read();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [client]);
  // 新しい行が来たら、末尾を見せる
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines]);
  return (
    <Dialog title={t("logs")} onClose={props.onClose} wide>
      <p className="muted">{t("logsNote")}</p>
      <pre className="log-box" ref={box} data-testid="log-box">
        {lines.length === 0
          ? t("logsEmpty")
          : lines.map((l) => (
              <div key={l.seq} data-level={l.level}>
                {clock(l.unix_ms)} {l.level.toUpperCase().padEnd(5)} {l.text}
              </div>
            ))}
      </pre>
    </Dialog>
  );
}

// place: データの置き場の中の場所 (キャッシュは、声のフォルダの中の latent-* というファイル)
const TARGETS: { id: ResetTarget; label: Key; help: Key; place: string[] }[] = [
  { id: "settings", label: "resetSettings", help: "resetSettingsHelp", place: ["settings.json"] },
  { id: "voices", label: "voices", help: "resetVoicesHelp", place: ["voices"] },
  { id: "cache", label: "cache", help: "resetCacheHelp", place: ["voices", "*", "latent-*"] },
  { id: "models", label: "models", help: "resetModelsHelp", place: ["models"] },
  { id: "codec", label: "codec", help: "resetCodecHelp", place: ["codec"] },
  { id: "downloads", label: "resetDownloads", help: "resetDownloadsHelp", place: ["downloads"] },
  { id: "runtime", label: "resetRuntime", help: "resetRuntimeHelp", place: ["runtime"] },
];

/** データの置き場と使用量、区分を選んでの初期化。 */
export function DataDialog(props: { data: AppData; actions: Actions; onClose: () => void }) {
  const t = useT();
  const { client, status } = props.data;
  const [dir, setDir] = useState("");
  const [usage, setUsage] = useState<DataUsage | null>(null);
  const [picked, setPicked] = useState<ResetTarget[]>([]);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ResetReport | null>(null);
  const { fail, reload } = props.actions;
  useEffect(() => {
    client
      .data()
      .then((result) => {
        setDir(result.data_dir);
        setUsage(result.usage);
      })
      .catch(fail);
  }, [client, fail]);

  // 区分ごとの「いまあるもの」(無ければ null = 選べない)
  const amount = (id: ResetTarget): string | null => {
    if (!usage) return null;
    const some = (bytes: number, count?: string) =>
      bytes > 0 || count ? [count, bytes > 0 ? gigabytes(bytes) : null].filter(Boolean).join(" · ") : null;
    switch (id) {
      case "settings":
        return usage.settings ? t("resetSettingsExists") : null;
      case "voices":
        return usage.voices > 0 ? some(usage.voices_bytes, t("countItems", { n: usage.voices })) : null;
      case "cache":
        return some(usage.cache_bytes);
      case "models":
        return usage.models > 0 ? some(usage.models_bytes, t("countItems", { n: usage.models })) : null;
      case "codec":
        return some(usage.codec_bytes);
      case "downloads":
        return some(usage.downloads_bytes);
      case "runtime":
        return some(usage.runtime_bytes);
    }
  };
  // Windows の置き場なら区切りは \
  const placeOf = (parts: string[]) => {
    const sep = dir.includes("\\") ? "\\" : "/";
    return [dir.replace(/[\\/]+$/, ""), ...parts].join(sep);
  };
  const usable = TARGETS.map((x) => x.id).filter((id) => amount(id) !== null);
  const toggle = (id: ResetTarget, on: boolean) =>
    setPicked(on ? [...picked.filter((x) => x !== id), id] : picked.filter((x) => x !== id));
  const stops = picked.some((x) => x !== "cache" && x !== "downloads") && status.state !== "stopped";
  const run = async () => {
    setBusy(true);
    try {
      const result = await client.reset(picked);
      setReport(result.reset);
      setUsage(result.usage);
      setPicked([]);
      await reload();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
      setConfirming(false);
    }
  };

  return (
    <Dialog title={t("data")} onClose={props.onClose}>
      <dl className="info">
        <dt>{t("dataDir")}</dt>
        <dd data-testid="data-dir">{dir || "—"}</dd>
      </dl>
      {report ? (
        <div className="notice stack tight" data-testid="reset-result" role="status">
          <span>{t("resetDone", { size: gigabytes(report.freed_bytes) })}</span>
          {report.failed.length > 0 ? (
            <div className="danger small">
              {t("resetFailed")}
              {report.failed.map((f) => (
                <div key={f}>{f}</div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
      {!confirming ? (
        <>
          <p className="muted small">{t("dataHelp")}</p>
          <div className="pick-rows" data-testid="data-targets">
            {TARGETS.map((x) => {
              const value = amount(x.id);
              return (
                <label className="pick-row" key={x.id} data-disabled={value === null ? "true" : undefined}>
                  <input
                    type="checkbox"
                    checked={picked.includes(x.id)}
                    disabled={value === null}
                    data-testid={`pick-${x.id}`}
                    onChange={(e) => toggle(x.id, e.target.checked)}
                  />
                  <span className="row-label">
                    <span>{t(x.label)}</span>
                    <Tip
                      tip={
                        <>
                          {t(x.help)}
                          {dir ? <p>{placeOf(x.place)}</p> : null}
                        </>
                      }
                      className="row-mark"
                      testId={`help-${x.id}`}
                    >
                      <span aria-hidden="true">i</span>
                    </Tip>
                  </span>
                  <span className="num muted" data-testid={`usage-${x.id}`}>
                    {value ?? "—"}
                  </span>
                </label>
              );
            })}
          </div>
          <div className="row">
            <button
              disabled={usable.length === 0}
              onClick={() => setPicked(picked.length === usable.length ? [] : usable)}
              data-testid="pick-all"
            >
              {t("dataSelectAll")}
            </button>
            <button
              className="danger"
              disabled={picked.length === 0}
              onClick={() => {
                setReport(null);
                setConfirming(true);
              }}
              data-testid="reset-open"
            >
              {t("dataReset")}
            </button>
          </div>
        </>
      ) : (
        <div className="notice error stack" data-testid="reset-confirm" role="alertdialog">
          <strong>{t("resetConfirmTitle")}</strong>
          <div className="pick-rows">
            {TARGETS.filter((x) => picked.includes(x.id)).map((x) => (
              <div className="pick-row" key={x.id}>
                <span />
                <span>{t(x.label)}</span>
                <span className="num">{amount(x.id)}</span>
              </div>
            ))}
          </div>
          {stops ? <span>{t("resetStops")}</span> : null}
          {picked.includes("models") || picked.includes("codec") ? <span>{t("resetRedownload")}</span> : null}
          <div className="row">
            <button onClick={() => setConfirming(false)} disabled={busy} data-testid="reset-cancel">
              {t("cancel")}
            </button>
            <button className="danger" onClick={() => void run()} disabled={busy} data-testid="reset-do">
              {t("resetDo")}
            </button>
          </div>
        </div>
      )}
    </Dialog>
  );
}
