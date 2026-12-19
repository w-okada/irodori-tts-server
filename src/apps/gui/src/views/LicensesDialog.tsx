import { useEffect, useState } from "react";
import type { AppData } from "../App";
import { Dialog } from "../components/Dialog";
import { useT } from "../prefs";

/** public/licenses.json (tools/gen-licenses.mjs が作る)。text は texts の番号で、文面が無いものは -1。 */
interface Licenses {
  /** このアプリ自身のライセンスの全文。 */
  app: string;
  packages: { name: string; version: string; license: string; url: string; text: number }[];
  texts: string[];
}

/** ライセンス情報: このアプリ、取得するモデルと codec、配布物に入っているソフトウェア。 */
export function LicensesDialog(props: { data: AppData; onClose: () => void }) {
  const t = useT();
  const { info, status } = props.data;
  const [licenses, setLicenses] = useState<Licenses | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    // 一覧は大きい (1 MB を超える) ので、開いたときにだけ読む
    fetch("./licenses.json")
      .then((r) => (r.ok ? (r.json() as Promise<Licenses>) : Promise.reject(new Error(String(r.status)))))
      .then(setLicenses)
      .catch(() => setFailed(true));
  }, []);

  return (
    <Dialog title={t("licenses")} onClose={props.onClose} wide>
      <section className="stack">
        <h3>{t("licensesApp")}</h3>
        <div className="licenses" data-testid="license-app">
          <details>
            <summary>
              <span>
                {info.name} {info.version}
              </span>
              <span className="muted">MIT</span>
            </summary>
            {licenses ? <pre>{licenses.app}</pre> : null}
          </details>
        </div>
      </section>
      <section className="stack">
        <h3>{t("licensesModels")}</h3>
        <dl className="info" data-testid="license-models">
          {status.downloads
            .filter((d) => d.kind !== "runtime")
            .map((d) => (
              <div className="license-row" key={d.id}>
                <dt>
                  {d.name}{" "}
                  <a href={d.url} target="_blank" rel="noreferrer">
                    {d.repo}
                  </a>
                </dt>
                <dd>{d.license}</dd>
              </div>
            ))}
        </dl>
        <p className="notice" data-testid="license-models-note">
          {t("licensesModelsNote")}
        </p>
      </section>
      <section className="stack">
        <h3>{t("licensesSoftware")}</h3>
        <span className="muted">{t("licensesSoftwareNote")}</span>
        {failed ? <div className="notice error">{t("licensesFailed")}</div> : null}
        {licenses ? (
          <div className="licenses" data-testid="license-list">
            {licenses.packages.map((p) => (
              <details key={`${p.name}@${p.version}`}>
                <summary>
                  <span>
                    {p.name} {p.version}
                  </span>
                  <span className="muted">{p.license}</span>
                </summary>
                {p.url ? (
                  <a href={p.url} target="_blank" rel="noreferrer">
                    {p.url}
                  </a>
                ) : null}
                {p.text >= 0 ? <pre>{licenses.texts[p.text]}</pre> : null}
              </details>
            ))}
          </div>
        ) : null}
      </section>
    </Dialog>
  );
}
