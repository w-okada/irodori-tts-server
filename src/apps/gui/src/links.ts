import type { Key } from "./i18n";

// ヘッダに出す外部リンク (文字のリンク。別タブで開く)。URL が空のものは表示しない。
// label があれば、その文言 (言語ごと) を表示に使う。name はツールチップに出す行き先の名前。
export const links: { name: string; label?: Key; url: string }[] = [
  { name: "GitHub", url: "https://github.com/w-okada/irodori-tts-server" },
  { name: "Buy Me a Coffee", label: "support", url: "https://www.buymeacoffee.com/wokad" },
];
