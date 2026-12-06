"""WCAG 2.1 AA spot check of both running web apps (NFR-043), in a headless Chromium browser.

Opens every page and every dashboard view in light and dark themes and checks: accessible names of buttons and
links, labels of form fields, image alt text, text contrast (4.5:1, or 3:1 for large text), duplicate ids, and the
page language. Then presses Tab through each page and confirms each focused element looks different.
It is a spot check, not a full audit: it does not judge reading order, screen reader output, or zoom.

    uv run python scripts/check_accessibility.py
    uv run python scripts/check_accessibility.py --browser /usr/bin/google-chrome

Exit code 0: no finding. 1: findings, listed. 2: the check could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
AUDIT = (Path(__file__).with_name("accessibility_audit.js")).read_text(encoding="utf-8")
BROWSERS = ("brave-browser", "google-chrome", "chromium", "chromium-browser", "chrome", "msedge")
FOCUSED = """(() => { const e = document.activeElement; if (!e || e === document.body) return null;
 const r = e.getBoundingClientRect(); const d = e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + ' "' +
 (e.textContent || e.getAttribute('aria-label') || '').trim().slice(0, 25) + '"';
 return {d, x: Math.max(0, r.x - 6), y: Math.max(0, r.y - 6), w: r.width + 12, h: r.height + 12}; })()"""


def env_value(name: str, default: str) -> str:
    """The value from the environment, else from .env, else the default."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return value.strip()
    return default


class Page:
    def __init__(self, ws) -> None:
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            message = json.loads(await self.ws.recv())
            if message.get("id") == self.n:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message.get("result", {})

    async def js(self, expression: str):
        result = await self.call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    async def tab(self) -> None:
        for kind in ("keyDown", "keyUp"):
            await self.call("Input.dispatchKeyEvent", type=kind, key="Tab", code="Tab", windowsVirtualKeyCode=9)

    async def shot(self, box: dict) -> str:
        clip = {"x": box["x"], "y": box["y"], "width": max(1, box["w"]), "height": max(1, box["h"]), "scale": 1}
        data = (await self.call("Page.captureScreenshot", format="png", clip=clip))["data"]
        return hashlib.sha1(base64.b64decode(data)).hexdigest()


async def audit_pages(page: Page, pages: list[tuple[str, str]]) -> list[str]:
    findings = []
    for theme in ("light", "dark"):
        await page.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": theme}])
        for name, url in pages:
            await page.call("Page.navigate", url=url)
            await asyncio.sleep(2.5)
            for view in await page.js(AUDIT + "; listViews()") or [None]:
                if view is not None:
                    await page.js(f"clickView({json.dumps(view)})")
                    await asyncio.sleep(1.2)
                found = await page.js(AUDIT + "; audit()")
                where = f"{theme} | {name}" + (f" | {view}" if view else "")
                if found["lang"] == "MISSING":
                    findings.append(f"{where}: the page has no lang attribute")
                for kind in ("unnamed", "unlabeled", "noalt", "contrast", "dupids"):
                    findings += [f"{where}: {kind}: {item}" for item in found[kind]]
    return findings


async def check_focus(page: Page, pages: list[tuple[str, str]]) -> list[str]:
    findings = []
    await page.call("Emulation.setFocusEmulationEnabled", enabled=True)
    for name, url in pages:
        await page.call("Page.navigate", url=url)
        await asyncio.sleep(2.5)
        for _ in range(30):
            await page.tab()
            await asyncio.sleep(0.25)
            box = await page.js(FOCUSED)
            if not box or box["w"] < 13:
                continue
            focused = await page.shot(box)
            await page.js("window.__nimbusFocus = document.activeElement; document.activeElement.blur(); 1")
            await asyncio.sleep(0.25)
            plain = await page.shot(box)
            await page.js("window.__nimbusFocus.focus({focusVisible: true}); 1")
            await asyncio.sleep(0.1)
            if focused == plain:
                findings.append(f"{name}: focus is not visible on {box['d']}")
    return sorted(set(findings))


def free_port() -> int:
    """A free local port, so two checks at the same time never share one browser."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def run(browser: str, pages: list[tuple[str, str]]) -> list[str]:
    port = free_port()
    with tempfile.TemporaryDirectory() as profile:
        process = subprocess.Popen(
            [browser, "--headless=new", f"--remote-debugging-port={port}", "--no-first-run", f"--user-data-dir={profile}",
             "--window-size=1366,900", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            tabs: list[dict] = []
            for _ in range(75):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2))
                    break
                except OSError:
                    time.sleep(0.2)
            target = next(tab["webSocketDebuggerUrl"] for tab in tabs if tab.get("type") == "page")
            async with websockets.connect(target, max_size=2**26) as ws:
                page = Page(ws)
                await page.call("Runtime.enable")
                await page.call("Page.enable")
                return await audit_pages(page, pages) + await check_focus(page, pages)
        finally:
            await close_browser(port)
            process.terminate()
            process.wait(timeout=10)


async def close_browser(port: int) -> None:
    """Ask the browser to quit. `brave-browser` and some `chrome` commands are launcher scripts, so stopping the
    launcher process leaves the real browser running."""
    try:
        version = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=2))
        async with websockets.connect(version["webSocketDebuggerUrl"]) as ws:
            await ws.send(json.dumps({"id": 1, "method": "Browser.close"}))
            await asyncio.wait_for(ws.recv(), timeout=5)
    except (OSError, KeyError, ValueError, asyncio.TimeoutError, websockets.exceptions.WebSocketException):
        pass  # already gone


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--browser", help="Path of a Chromium-based browser. The default finds Brave, Chrome, or Chromium.")
    args = parser.parse_args()
    browser = args.browser or next((path for name in BROWSERS if (path := shutil.which(name))), None)
    if not browser:
        print("No Chromium-based browser found. Give one with --browser.", file=sys.stderr)
        return 2
    app = f"http://{env_value('HOST', '127.0.0.1')}:{env_value('PORT', '8000')}"
    bench = f"http://{env_value('BENCH_HOST', '127.0.0.1')}:{env_value('BENCH_PORT', '8102')}"
    pages = [("app chat", f"{app}/"), ("app dashboard", f"{app}/dashboard.html"),
             ("app manifest", f"{app}/manifest.html"), ("bench", f"{bench}/")]
    try:
        for _, url in pages:
            urllib.request.urlopen(url, timeout=5).close()
    except OSError as exc:
        print(f"A web app is not running ({exc}). Start both with: uv run python scripts/nimbusctl.py start", file=sys.stderr)
        return 2
    try:
        findings = asyncio.run(run(browser, pages))
    except (OSError, RuntimeError, StopIteration, websockets.WebSocketException) as exc:
        print(f"The check could not run: {exc}", file=sys.stderr)
        return 2
    for finding in findings:
        print(finding)
    print(f"{len(findings)} findings on {len(pages)} pages, light and dark themes.")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
