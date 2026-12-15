import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";

const fragment = await readFile(new URL("../artifacts/mockups/neurobot-workbench.html", import.meta.url), "utf8");
const head = '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">';

// Chrome's debugging pipe carries NUL-delimited JSON and needs no network listener.
async function* messages(pipe) {
  let pending = "";
  for await (const chunk of pipe.setEncoding("utf8")) {
    const packets = (pending + chunk).split("\0");
    pending = packets.pop();
    for (const packet of packets) yield JSON.parse(packet);
  }
}

async function startBrowser(t) {
  const profile = await mkdtemp(join(tmpdir(), "neurobot-camera-"));
  const chrome = spawn(process.env.CHROME_BIN || "google-chrome", [
    "--headless", "--remote-debugging-pipe", "--disable-background-networking",
    "--no-first-run", "--user-data-dir=" + profile, "about:blank",
  ], { stdio: ["ignore", "ignore", "inherit", "pipe", "pipe"] });
  t.after(async () => {
    if (chrome.pid && chrome.exitCode === null && chrome.signalCode === null) {
      const stopped = once(chrome, "exit");
      chrome.kill();
      await stopped;
    }
    await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  });
  await once(chrome, "spawn");
  const replies = messages(chrome.stdio[4]);
  let sequence = 0;
  let sessionId;
  async function send(method, params = {}, targetSession = sessionId) {
    const id = ++sequence;
    chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId: targetSession }) + "\0");
    for (;;) {
      const { value, done } = await replies.next();
      assert.ok(!done, "Chrome closed its debugging pipe");
      if (value.id !== id) continue;
      assert.ok(!value.error, JSON.stringify(value.error));
      return value.result;
    }
  }
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  ({ sessionId } = await send("Target.attachToTarget", { targetId, flatten: true }));
  async function evaluate(expression, targetSession) {
    const { result, exceptionDetails } = await send("Runtime.evaluate", {
      expression, awaitPromise: true, returnByValue: true,
    }, targetSession);
    assert.ok(!exceptionDetails, result.description);
    return result.value;
  }
  return { send, evaluate };
}

test("robot camera fullscreen", { timeout: 30000 }, async (t) => {
  const browser = await startBrowser(t);
  const { send } = browser;
  let viewerSession;
  const evaluate = (expression) => browser.evaluate(expression, viewerSession);
  async function clickButton() {
    const point = await evaluate(`(() => {
      const {x, y, width, height} = button.getBoundingClientRect();
      return {x: x + width / 2, y: y + height / 2};
    })()`);
    for (const type of ["mousePressed", "mouseReleased"]) {
      await send("Input.dispatchMouseEvent", { type, ...point, button: "left", clickCount: 1 }, viewerSession);
    }
  }
  async function pressEscape() {
    for (const type of ["keyDown", "keyUp"]) {
      await send("Input.dispatchKeyEvent", { type, key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 }, viewerSession);
    }
  }
  async function waitFor(expression, description = expression) {
    const expires = Date.now() + 3000;
    while (Date.now() < expires) {
      if (await evaluate(expression)) return;
      await delay(20);
    }
    assert.fail(description);
  }

  for (const mode of ["native", "restricted iframe", "request rejected"]) {
    await t.test(mode, async () => {
      const embedded = mode === "restricted iframe";
      viewerSession = undefined;
      const width = embedded ? 360 : 900;
      await send("Emulation.setDeviceMetricsOverride", { width, height: 650, deviceScaleFactor: 1, mobile: embedded });
      await send("Emulation.setTouchEmulationEnabled", { enabled: embedded });
      const page = head + fragment;
      const host = head + `<style>body{margin:0}iframe{display:block;border:0;width:100%;height:440px}</style>
        <iframe sandbox="allow-scripts" allow="fullscreen 'none'"></iframe>`;
      await send("Page.navigate", {
        url: "data:text/html;base64," + Buffer.from(embedded ? host : page).toString("base64"),
      });
      await waitFor(embedded ? "!!document.querySelector('iframe')" : "!!document.querySelector('.nb-camera-view')");
      if (embedded) {
        await evaluate(`new Promise(resolve => {
          const frame = document.querySelector("iframe");
          frame.onload = () => resolve(true);
          frame.srcdoc = ${JSON.stringify(page)};
        })`);
        const { targetInfos } = await send("Target.getTargets");
        const frame = targetInfos.find(target => target.type === "iframe");
        assert.ok(frame, "the sandboxed camera frame must be loaded");
        ({ sessionId: viewerSession } = await send("Target.attachToTarget", { targetId: frame.targetId, flatten: true }));
        await send("Emulation.setTouchEmulationEnabled", { enabled: true }, viewerSession);
      }
      await evaluate(`
        window.doc = document;
        window.view = doc.querySelector(".nb-camera-view");
        window.screenBox = doc.querySelector(".nb-screen");
        window.button = view.querySelector("button");
        window.photo = view.querySelector("img");
        window.dialog = doc.querySelector("dialog");
        window.geometry = () => [...doc.querySelectorAll(".nb-pane, .nb-screen, .nb-module")]
          .map(el => el.getBoundingClientRect().toJSON());
        window.original = JSON.stringify(geometry());
      `);
      assert.equal(await evaluate("doc.fullscreenEnabled"), !embedded);
      await waitFor("photo.naturalWidth > 0");
      if (embedded) assert.ok(await evaluate("button.offsetWidth >= 44 && button.offsetHeight >= 44"));
      if (mode === "request rejected") {
        await evaluate('view.requestFullscreen = () => Promise.reject(new DOMException("Denied", "NotAllowedError"))');
      }
      const exits = [clickButton, pressEscape];
      if (mode === "native") exits.push(() => evaluate("document.exitFullscreen()"));
      for (const close of exits) {
        await clickButton();
        await waitFor('button.ariaExpanded === "true"');
        assert.equal(await evaluate("doc.fullscreenElement === view"), mode === "native");
        assert.equal(await evaluate("dialog.matches(':modal')"), mode !== "native");
        assert.ok(await evaluate(`
          button.textContent.trim() === "收起" && doc.activeElement === button &&
          getComputedStyle(photo).objectFit === "contain" &&
          view.clientWidth === doc.defaultView.innerWidth && view.clientHeight === doc.defaultView.innerHeight
        `));
        await close();
        await waitFor('button.ariaExpanded === "false"', `${mode}: ${close.name} should restore the workbench`);
        assert.ok(await evaluate(`
          button.textContent.trim() === "全屏" && doc.activeElement === button &&
          !doc.fullscreenElement && !dialog.open && view.parentElement === screenBox &&
          view.querySelector("img") === photo && getComputedStyle(photo).objectFit === "cover" &&
          JSON.stringify(geometry()) === original
        `));
      }
    });
  }
});
