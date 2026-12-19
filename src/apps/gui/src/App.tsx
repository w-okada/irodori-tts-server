import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, Client, findEndpoint } from "./api/client";
import type { Codec, Info, Model, Settings, Status, Voice } from "./api/types";
import { languages, type Lang } from "./i18n";
import { links } from "./links";
import { setLang, setTheme, usePrefs, useT } from "./prefs";
import { useSpeech } from "./speech";
import { DataDialog, LogsDialog } from "./views/DataDialogs";
import { DownloadsCard } from "./views/Downloads";
import { LicensesDialog } from "./views/LicensesDialog";
import { ModelsDialog } from "./views/ModelsDialog";
import { AdvancedDialog, ServerInfoDialog } from "./views/SettingsDialogs";
import { ModelCard, PlayerCard, TextCard } from "./views/SpeakCards";
import { PerformanceCard, PortraitCard } from "./views/StatusCards";
import { VoicesCard } from "./views/VoicesCard";

export interface AppData {
  client: Client;
  info: Info;
  status: Status;
  settings: Settings;
  models: Model[];
  /** 高品質版の codec (48 kHz。任意)。 */
  codec: Codec;
  /** 高速デコーダつきの codec (24 kHz。既定)。 */
  fastDecoder: Codec;
  voices: Voice[];
}

export interface Actions {
  /** 失敗を右上に出す。 */
  fail: (error: unknown) => void;
  /** 操作を実行し、失敗したら右上に出す。終わったら全体を読み直す。 */
  run: (action: () => Promise<unknown>) => Promise<boolean>;
  reload: () => Promise<void>;
}

type DialogName = "models" | "advanced" | "server" | "logs" | "data" | "licenses" | null;

function message(error: unknown): string {
  if (error instanceof ApiError) return `${error.code}: ${error.message}`;
  return error instanceof Error ? error.message : String(error);
}

function Header(props: { info: Info | null; connected: boolean }) {
  const t = useT();
  const { lang, theme } = usePrefs();
  const state = props.connected ? "ok" : props.info ? "bad" : "wait";
  const label = props.connected ? t("connected") : props.info ? t("disconnected") : t("connecting");
  return (
    <header className="header">
      <div className="header-inner">
        <div className="row">
          <h1>{t("appName")}</h1>
          {props.info ? (
            <span className="version" data-testid="version">
              v{props.info.version}
            </span>
          ) : null}
          <span className="dot" data-state={state} />
          <span className="muted" data-testid="connection">
            {label}
          </span>
        </div>
        <div className="row">
          <nav className="header-links" data-testid="header-links">
            {links
              .filter((l) => l.url)
              .map((l) => (
                <a
                  key={l.name}
                  href={l.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={t("linkNewTab", { name: l.name })}
                >
                  {l.label ? t(l.label) : l.name}
                </a>
              ))}
          </nav>
          <button onClick={() => setTheme(theme === "dark" ? "light" : "dark")} data-testid="theme">
            {t("theme")}: {theme === "dark" ? t("themeDark") : t("themeLight")}
          </button>
          <select
            aria-label={t("language")}
            value={lang}
            onChange={(e) => setLang(e.target.value as Lang)}
            data-testid="language"
          >
            {languages.map((l) => (
              <option key={l.id} value={l.id}>
                {l.name}
              </option>
            ))}
          </select>
        </div>
      </div>
    </header>
  );
}

export function App() {
  const t = useT();
  const [data, setData] = useState<AppData | null>(null);
  const [connected, setConnected] = useState(false);
  const [errors, setErrors] = useState<{ id: number; text: string }[]>([]);
  const [dialog, setDialog] = useState<DialogName>(null);
  const clientRef = useRef<Client | null>(null);
  const revs = useRef({ models: -1, voices: -1 });
  const nextError = useRef(1);

  const fail = useCallback((e: unknown) => {
    const id = nextError.current++;
    setErrors((list) => [...list.slice(-3), { id, text: message(e) }]);
    window.setTimeout(() => setErrors((list) => list.filter((x) => x.id !== id)), 10000);
  }, []);

  const reload = useCallback(async () => {
    const client = clientRef.current;
    if (!client) return;
    const [info, status, settings, models, voices] = await Promise.all([
      client.info(),
      client.status(),
      client.settings(),
      client.models(),
      client.voices(),
    ]);
    revs.current = { models: status.models_rev, voices: status.voices_rev };
    setData({
      client,
      info,
      status,
      settings,
      models: models.models,
      codec: models.codec,
      fastDecoder: models.fast_decoder,
      voices,
    });
    setConnected(true);
  }, []);

  const run = useCallback(
    async (action: () => Promise<unknown>) => {
      try {
        await action();
        await reload();
        return true;
      } catch (e) {
        fail(e);
        return false;
      }
    },
    [fail, reload],
  );

  // 起動: サーバを見つけて全体を読む。その後は状態を 1 秒ごとに読み、一覧が変わっていたら読み直す
  useEffect(() => {
    let timer: number | undefined;
    let stopped = false;
    void (async () => {
      try {
        clientRef.current = new Client(await findEndpoint());
        await reload();
      } catch (e) {
        fail(e);
      }
      const tick = async () => {
        const client = clientRef.current;
        if (stopped || !client) return;
        try {
          const status = await client.status();
          if (status.models_rev !== revs.current.models || status.voices_rev !== revs.current.voices)
            await reload();
          else {
            setData((d) => (d ? { ...d, status } : d));
            setConnected(true);
          }
        } catch {
          setConnected(false); // 次の回でまた試す
        }
        timer = window.setTimeout(tick, 1000);
      };
      timer = window.setTimeout(tick, 1000);
    })();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [fail, reload]);

  const speech = useSpeech(data?.client ?? null, fail);
  const actions: Actions = { fail, run, reload };
  const close = () => setDialog(null);
  return (
    <>
      <Header info={data?.info ?? null} connected={connected} />
      <main className="main">
        {data && !connected ? (
          <div className="notice error" data-testid="offline">
            {t("disconnectedDetail")}
          </div>
        ) : null}
        {data ? (
          <>
            <DownloadsCard data={data} actions={actions} />
            <VoicesCard data={data} actions={actions} />
            <div className="columns">
              <div className="stack">
                <PortraitCard data={data} />
                <PerformanceCard speech={speech} />
              </div>
              <div className="stack">
                <ModelCard data={data} actions={actions} onManage={() => setDialog("models")} />
                <TextCard data={data} speech={speech} />
                <PlayerCard data={data} speech={speech} />
              </div>
            </div>
            <section className="card">
              <h2>{t("moreOptions")}</h2>
              <div className="row">
                <button onClick={() => setDialog("advanced")} data-testid="open-advanced">
                  {t("advancedSettings")}
                </button>
                <button onClick={() => setDialog("server")} data-testid="open-server">
                  {t("serverInfo")}
                </button>
                <button onClick={() => setDialog("logs")} data-testid="open-logs">
                  {t("logs")}
                </button>
                <button onClick={() => setDialog("data")} data-testid="open-data">
                  {t("data")}
                </button>
                <button onClick={() => setDialog("licenses")} data-testid="open-licenses">
                  {t("licenses")}
                </button>
              </div>
            </section>
          </>
        ) : null}
      </main>
      {data && dialog === "models" ? <ModelsDialog data={data} actions={actions} onClose={close} /> : null}
      {data && dialog === "advanced" ? (
        <AdvancedDialog data={data} actions={actions} onClose={close} />
      ) : null}
      {data && dialog === "server" ? <ServerInfoDialog data={data} onClose={close} /> : null}
      {data && dialog === "logs" ? <LogsDialog data={data} onClose={close} /> : null}
      {data && dialog === "data" ? <DataDialog data={data} actions={actions} onClose={close} /> : null}
      {data && dialog === "licenses" ? <LicensesDialog data={data} onClose={close} /> : null}
      <div className="toasts" role="alert">
        {errors.map((e) => (
          <div className="toast" key={e.id}>
            <span>{e.text}</span>
            <button onClick={() => setErrors((list) => list.filter((x) => x.id !== e.id))}>
              {t("close")}
            </button>
          </div>
        ))}
      </div>
    </>
  );
}
