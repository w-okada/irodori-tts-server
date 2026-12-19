// Run against serve.py. Optional arguments: site URL, reference audio, output directory.
import assert from "node:assert/strict";
import { join } from "node:path";
import { chromium } from "../gui/node_modules/playwright-core/index.mjs";

const [url = "http://127.0.0.1:18890/", ref, out] = process.argv.slice(2);
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1180, height: 790 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") console.error(m.text());
    if (
      /wasm streaming compile failed|falling back to ArrayBuffer/i.test(
        m.text(),
      )
    )
      errors.push(m.text());
  });
  page.on("request", (r) => {
    if (
      r.method() !== "GET" ||
      ![new URL(url).origin, "null"].includes(new URL(r.url()).origin)
    )
      errors.push(r.url());
  });
  page.on("websocket", (w) => errors.push(w.url()));
  // Use a real Web Audio clock even on a machine without an output device.
  await page.addInitScript(() => {
    // Record worker messages before the app schedules sound, using the real playback path.
    window.playbackEvents = [];
    window.Worker = class extends Worker {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", ({ data }) => {
          if (["audio", "done", "stopped"].includes(data.type))
            window.playbackEvents.push(data.type);
        });
      }
    };
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      window.playbackEvents.push("start");
      return start.apply(this, args);
    };
    window.AudioContext = class extends AudioContext {
      constructor() {
        super({ sinkId: { type: "none" } });
      }
    };
  });
  await page.goto(url);
  const click = (id) => page.locator("#" + id).click();
  async function wait(selector) {
    await page.waitForSelector(selector + ", #error:not([hidden])", {
      timeout: 120000,
    });
    assert.equal(await page.locator("#error").textContent(), "");
  }
  await wait("#load:enabled");
  const waitForEnd = page.getByRole("checkbox", {
    name: "生成終了を待って再生",
  });
  assert(await waitForEnd.isChecked());
  if (process.env.MODEL) await page.selectOption("#model", process.env.MODEL);
  await page.evaluate(() => document.fonts.ready);
  if (out) await page.screenshot({ path: join(out, "before.png") });
  await click("load");
  await wait("#speak:enabled");
  console.log(await page.locator("#status").textContent());
  // Worker-initiated requests do not appear in the page's resource timeline.
  // There must be just one page fetch per runtime file, even with seven pthreads.
  const assets = await page.evaluate(() =>
    performance
      .getEntriesByType("resource")
      .filter((entry) => entry.initiatorType === "fetch")
      .map((entry) => new URL(entry.name).pathname.split("/").at(-1)),
  );
  for (const pattern of [
    /^irn-(mt|st)\.wasm$/,
    /^irn-(mt|st)\.mjs$/,
    /^model\.irn$/,
    /^weights\.pth$/,
  ]) {
    assert.equal(
      assets.filter((name) => pattern.test(name)).length,
      1,
      String(pattern),
    );
  }
  // All assets have loaded. Synthesis must work offline.
  await page.context().setOffline(true);
  async function generate(name) {
    const buffered = await waitForEnd.isChecked();
    await page.evaluate(() => {
      window.playbackEvents.length = 0;
    });
    await click("speak");
    await wait("#save:not([hidden])");
    const events = await page.evaluate(() => window.playbackEvents);
    const blocks = events.filter((e) => e === "audio").length;
    assert(blocks > 0 && events.includes("done"));
    assert.equal(events.filter((e) => e === "start").length, blocks);
    assert.equal(events.indexOf("start") > events.indexOf("done"), buffered);
    const pending = page.waitForEvent("download");
    await click("save");
    const file = await pending;
    if (out) await file.saveAs(join(out, name + ".wav"));
    const stats = await page.evaluate(async () => {
      const b = await (
        await fetch(document.querySelector("#save").href)
      ).arrayBuffer();
      const v = new DataView(b);
      const x = new Int16Array(b, 44);
      return {
        rate: v.getUint32(24, true),
        n: x.length,
        peak: x.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
      };
    });
    assert.equal(stats.rate, 48000);
    assert(stats.n > 10000 && stats.peak > 100);
    console.log(name, stats, await page.locator("#timing").textContent());
    if (out) await page.screenshot({ path: join(out, name + ".png") });
    await wait("#speak:not(.stop)");
  }
  if (await page.locator("#byText").isEnabled()) {
    await page.fill("#text", "こんにちは。今日は良い天気ですね。");
    await generate("caption");
    await waitForEnd.uncheck();
    await generate("streaming");
    await waitForEnd.check();
    await page.evaluate(() => {
      window.playbackEvents.length = 0;
    });
    await page.fill("#text", "これは停止のテストです。".repeat(6));
    await click("speak");
    await page.waitForFunction(() => window.playbackEvents.includes("audio"));
    assert(await waitForEnd.isDisabled());
    await click("speak");
    await wait("#speak:not(.stop)");
    assert.match(await page.locator("#timing").textContent(), /停止/);
    assert(
      !(await page.evaluate(() => window.playbackEvents.includes("start"))),
    );
    await page.fill("#text", "こんにちは、今日は良い天気ですね。");
  }
  if (ref) {
    await click("byRef");
    await page.setInputFiles("#file", ref);
    await generate("reference");
  }
  await click("load");
  assert(await page.locator("#speak").isDisabled());
  await page.setViewportSize({ width: 370, height: 850 });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
