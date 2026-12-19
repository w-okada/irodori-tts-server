import { en, type Dict } from "./en";
import { ja } from "./ja";

// どの辞書も en.ts と同じキー一式を持つ (型 `Dict` で、欠けと余りがコンパイル時に分かる)。
const dictionaries = { en, ja } satisfies Record<string, Dict>;
export type Lang = keyof typeof dictionaries;
export const languages: { id: Lang; name: string }[] = [
  { id: "en", name: "English" },
  { id: "ja", name: "日本語" },
];

export function isLang(value: unknown): value is Lang {
  return typeof value === "string" && value in dictionaries;
}

/** 既定の言語: ブラウザ / OS の言語 (先頭の 2 文字) が一覧にあればそれ、無ければ en。 */
export function defaultLang(): Lang {
  for (const tag of navigator.languages?.length ? navigator.languages : [navigator.language]) {
    const code = tag.toLowerCase().split("-")[0];
    if (isLang(code)) return code;
  }
  return "en";
}

export type Key = keyof Dict;

/** `{name}` の形の差し込みを置き換える。 */
export function translate(lang: Lang, key: Key, vars?: Record<string, string | number>): string {
  let text: string = dictionaries[lang][key];
  if (vars) for (const [k, v] of Object.entries(vars)) text = text.replaceAll(`{${k}}`, String(v));
  return text;
}
