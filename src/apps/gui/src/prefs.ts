// 画面の言語とテーマ (この端末のブラウザに保存する)。
import { useCallback, useSyncExternalStore } from "react";
import { defaultLang, isLang, translate, type Key, type Lang } from "./i18n";

export type Theme = "light" | "dark";
interface Prefs {
  lang: Lang;
  theme: Theme;
}

function load(): Prefs {
  let lang: Lang = defaultLang();
  let theme: Theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    const savedLang = localStorage.getItem("irodori.lang");
    if (isLang(savedLang)) lang = savedLang;
    const savedTheme = localStorage.getItem("irodori.theme");
    if (savedTheme === "light" || savedTheme === "dark") theme = savedTheme;
  } catch {
    // 保存先が使えない環境では、既定のまま
  }
  return { lang, theme };
}

let prefs = load();
const listeners = new Set<() => void>();

function apply() {
  document.documentElement.dataset.theme = prefs.theme;
  document.documentElement.lang = prefs.lang;
}
apply();

function update(next: Partial<Prefs>) {
  prefs = { ...prefs, ...next };
  try {
    localStorage.setItem("irodori.lang", prefs.lang);
    localStorage.setItem("irodori.theme", prefs.theme);
  } catch {
    // 保存できなくても、この回の表示は変える
  }
  apply();
  listeners.forEach((f) => f());
}

export const setLang = (lang: Lang) => update({ lang });
export const setTheme = (theme: Theme) => update({ theme });

export function usePrefs(): Prefs {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    () => prefs,
  );
}

export type T = (key: Key, vars?: Record<string, string | number>) => string;

export function useT(): T {
  const { lang } = usePrefs();
  return useCallback((key, vars) => translate(lang, key, vars), [lang]);
}
