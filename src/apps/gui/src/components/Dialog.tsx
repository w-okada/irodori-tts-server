import { useEffect, useRef, type ReactNode } from "react";
import { useT } from "../prefs";

/** 画面中央のダイアログ。Esc と「閉じる」で閉じる。 */
export function Dialog(props: { title: string; onClose: () => void; wide?: boolean; children: ReactNode }) {
  const t = useT();
  const panel = useRef<HTMLDivElement>(null);
  // 閉じる関数は描画のたびに作り直されるので、最新のものを参照に持つ
  // (これを effect の依存に入れると、状態の定期的な読み直しのたびにフォーカスを奪い直し、開いたプルダウンが閉じてしまう)
  const onClose = useRef(props.onClose);
  onClose.current = props.onClose;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose.current();
    };
    window.addEventListener("keydown", onKey);
    panel.current?.focus(); // 開いたときに 1 回だけ
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return (
    <div
      className="overlay"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) props.onClose();
      }}
    >
      <div
        className={props.wide ? "dialog wide" : "dialog"}
        role="dialog"
        aria-modal="true"
        aria-label={props.title}
        tabIndex={-1}
        ref={panel}
      >
        <div className="dialog-head">
          <h2>{props.title}</h2>
          <button onClick={props.onClose}>{t("close")}</button>
        </div>
        <div className="dialog-body">{props.children}</div>
      </div>
    </div>
  );
}
