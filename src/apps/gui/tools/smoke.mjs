// 動いている irodori-server (--web-dir dist) の画面を開いて、読み上げまで通す確認。
//   node tools/smoke.mjs [http://127.0.0.1:18889] [スクリーンショットの出力先フォルダ] [アイコンにする画像]
// ブラウザは既にある Chromium を使う (CHROME で指定。取得はしない)。
import { chromium } from "playwright-core";

const url = process.argv[2] ?? "http://127.0.0.1:18889";
const out = process.argv[3] ?? "docs/screenshots";
const icon = process.argv[4];
const executablePath =
  process.env.CHROME ?? `${process.env.HOME}/.cache/ms-playwright/chromium-1254/chrome-linux64/chrome`;
const browser = await chromium.launch({
  executablePath,
  headless: true,
  args: ["--autoplay-policy=no-user-gesture-required", "--mute-audio"],
});
const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, locale: "ja-JP" });
const page = await context.newPage();
const problems = [];
page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
page.on("pageerror", (e) => problems.push(String(e)));
const shot = (name) => page.screenshot({ path: `${out}/${name}.png`, fullPage: true });
const closeDialog = () => page.getByRole("dialog").getByRole("button", { name: "閉じる" }).click();

await page.goto(url);
await page.getByTestId("engine-state").getByText("準備完了").waitFor({ timeout: 120000 });
if (icon) {
  // 確認用のボイスを、アイコンつきで追加する (最後に消す)
  await page.getByTestId("add-voice").click();
  await page.getByTestId("new-voice-name").fill("サンプルボイス");
  await page.getByTestId("mode-caption").click();
  await page.getByTestId("new-voice-caption").fill("落ち着いた低めの女性の声");
  await page.getByTestId("new-voice-icon").setInputFiles(icon);
  await page.getByTestId("sample-speak").click();
  await page.getByTestId("sample-audio").waitFor({ timeout: 120000 });
  await shot("add-voice");
  await page.getByTestId("new-voice-add").click();
  await page.locator(".slot img.portrait").waitFor();
  await page.getByTestId("edit-voice").click();
  await shot("edit-voice");
  await closeDialog();
}
await page.getByTestId("speak").click();
await page.getByTestId("stats-line").waitFor({ timeout: 120000 });
const stats = await page.getByTestId("performance").innerText();
await shot("main");
await page.getByTestId("theme").click();
await shot("main-other-theme");
await page.getByTestId("theme").click();
for (const name of ["models", "advanced", "server", "logs", "data"]) {
  await page.getByTestId(`open-${name}`).click();
  await page.getByRole("dialog").waitFor();
  await page.waitForTimeout(name === "logs" || name === "data" ? 800 : 100);
  await shot(name);
  await closeDialog();
}
await page.getByTestId("language").selectOption("en");
await shot("main-en");
await page.getByTestId("language").selectOption("ja");
if (icon) {
  page.on("dialog", (d) => d.accept());
  await page.getByTestId("edit-voice").click();
  await page.getByRole("dialog").getByRole("button", { name: "このボイスを削除" }).click();
  await page.getByRole("dialog").waitFor({ state: "detached" });
}
await browser.close();
console.log(stats.replace(/\n+/g, " | "));
if (problems.length) {
  console.error("problems:", problems);
  process.exit(1);
}
