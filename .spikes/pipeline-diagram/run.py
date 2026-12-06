"""Spike 12 check: load Cytoscape.js and diagram.js into the running dashboard in headless Brave, draw two real
recipes, click and hover a node with real mouse events, screenshot, and collect console errors.

Usage: run.py   (needs Nimbus on 127.0.0.1:8099 and out/pkg/package/dist/cytoscape.min.js)
"""

import asyncio
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LIBRARY = OUT / "pkg/package/dist/cytoscape.min.js"
PORT = 9335


async def main() -> dict:
    browser = subprocess.Popen(["/usr/bin/brave-browser", "--headless=new", f"--remote-debugging-port={PORT}", "--no-first-run",
                                "--disable-gpu", f"--user-data-dir={OUT / 'profile'}", "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        page = None
        for _ in range(100):
            try:
                page = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")) if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001 - the browser is still starting
                time.sleep(0.1)
        assert page, "the browser did not start"
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
            counter, errors = [0], []

            async def send(method: str, params: dict | None = None) -> dict:
                counter[0] += 1
                await ws.send(json.dumps({"id": counter[0], "method": method, "params": params or {}}))
                while True:
                    message = json.loads(await ws.recv())
                    if message.get("method") == "Runtime.exceptionThrown":
                        errors.append(message["params"]["exceptionDetails"].get("exception", {}).get("description", "exception")[:300])
                    if message.get("method") == "Runtime.consoleAPICalled" and message["params"]["type"] == "error":
                        errors.append(str(message["params"]["args"])[:300])
                    if message.get("id") == counter[0]:
                        return message.get("result", {})

            async def js(expression: str):
                result = await send("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True})
                if result.get("exceptionDetails"):
                    errors.append(result["exceptionDetails"].get("exception", {}).get("description", "evaluate failed")[:300])
                return result.get("result", {}).get("value")

            for domain in ("Page", "Runtime"):
                await send(f"{domain}.enable")
            await send("Emulation.setDeviceMetricsOverride", {"width": 1366, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await send("Page.navigate", {"url": "http://127.0.0.1:8099/dashboard"})
            await asyncio.sleep(2)
            started = time.perf_counter()
            await js(LIBRARY.read_text(encoding="utf-8"))
            load_ms = round((time.perf_counter() - started) * 1000, 1)
            await js((HERE / "diagram.js").read_text(encoding="utf-8"))
            report = {"cytoscape_version": await js("cytoscape.version"), "library_bytes": LIBRARY.stat().st_size, "inject_ms": load_ms}
            for kind, name in (("ingestion", "Gemma summary + questions"), ("retrieval", "R3 + LLM scores")):
                setup = f"""(async () => {{
                  const recipes = (await (await fetch('/api/testbench/recipes')).json()).recipes;
                  const recipe = recipes.find(r => r.kind === '{kind}' && r.name === {json.dumps(name)});
                  document.body.innerHTML = '<div id="d" style="width:1300px;height:420px;margin:20px;background:#09080f;border:1px solid #2b2040;border-radius:11px"></div>';
                  window.view = spikeDiagram(recipe, document.getElementById('d'));
                  const node = window.view.cy.nodes().filter(n => n.data('uses') === 1)[0] || window.view.cy.nodes()[1];
                  const p = node.renderedPosition(); const box = document.getElementById('d').getBoundingClientRect();
                  return {{ nodes: window.view.cy.nodes().length, edges: window.view.cy.edges().length, target: node.id(),
                            x: box.left + p.x, y: box.top + p.y, labels: window.view.cy.nodes().map(n => n.data('label').replaceAll('\\n', ' | ')) }};
                }})()"""
                drawn = await js(setup)
                await asyncio.sleep(0.5)
                for event in ("mouseMoved", "mousePressed", "mouseReleased"):
                    await send("Input.dispatchMouseEvent", {"type": event, "x": drawn["x"], "y": drawn["y"], "button": "left", "clickCount": 1})
                await asyncio.sleep(0.3)
                drawn["events"] = await js("window.view.events.map(e => e.type + ':' + (e.id || ''))")
                drawn["selected"] = await js("window.view.cy.$(':selected').map(n => n.id())")
                shot = await send("Page.captureScreenshot", {"format": "png", "clip": {"x": 0, "y": 0, "width": 1346, "height": 470, "scale": 1}})
                (OUT / f"{kind}.png").write_bytes(base64.b64decode(shot["data"]))
                report[kind] = drawn
            report["console_errors"] = errors
            return report
    finally:
        browser.terminate()


if __name__ == "__main__":
    result = asyncio.run(main())
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
