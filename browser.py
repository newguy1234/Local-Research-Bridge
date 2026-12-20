"""A local browser the model can use (Microsoft Edge driven by Playwright) with its own saved profile in
./data/browser_profile. You sign in to sites yourself, once, in the window it opens ("Open browser" in the
Connections tab); the profile keeps those sign-ins (and anything Edge's own password manager saves) on this
computer. The model never sees or types passwords: typing into password fields is refused, and sites can be
limited to an allow-list in data/browser_sites.json."""
import json
import threading
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "data" / "browser_profile"
SITES = HERE / "data" / "browser_sites.json"
_lock = threading.RLock()
_state = {"pw": None, "ctx": None, "page": None}


def allowed_sites():
    if not SITES.exists():
        SITES.write_text(json.dumps({"allow_all": True, "sites": []}, indent=1), encoding="utf-8")
    return json.loads(SITES.read_text(encoding="utf-8"))


def _check(url):
    cfg = allowed_sites()
    host = urlparse(url).hostname or ""
    if not cfg.get("allow_all") and not any(host == s or host.endswith("." + s) for s in cfg.get("sites", [])):
        raise PermissionError(f"{host} is not in the browser allow-list (Connections tab)")


def _page(headless=False):
    from playwright.sync_api import sync_playwright
    with _lock:
        if _state["ctx"] is None:
            _state["pw"] = sync_playwright().start()
            import platform_util as plat
            err = None
            for ch in plat.browser_channels():  # Edge/Chrome if installed, else Playwright's own Chromium
                try:
                    _state["ctx"] = _state["pw"].chromium.launch_persistent_context(
                        str(PROFILE), headless=headless, viewport={"width": 1280, "height": 860}, **({"channel": ch} if ch else {}))
                    break
                except Exception as e:
                    err = e
            if _state["ctx"] is None:
                raise RuntimeError(f"No browser could start ({err}). Install Chrome or Edge, or run: python -m playwright install chromium")
            _state["page"] = _state["ctx"].pages[0] if _state["ctx"].pages else _state["ctx"].new_page()
        return _state["page"]


def _text(page, n=6000):
    t = page.inner_text("body")
    links = page.eval_on_selector_all("a[href]", "els => els.slice(0,60).map(e => (e.innerText||'').trim().slice(0,60) + ' -> ' + e.href)")
    return f"{page.title()} | {page.url}\n\n{t[:n]}\n\nLinks:\n" + "\n".join(l for l in links if l.strip(" ->"))


def open_url(url):
    _check(url)
    with _lock:
        p = _page()
        p.goto(url, wait_until="domcontentloaded", timeout=45000)
        return _text(p)


def read():
    with _lock:
        return _text(_page())


def click(text):
    with _lock:
        p = _page()
        p.get_by_text(text, exact=False).first.click(timeout=10000)
        p.wait_for_load_state("domcontentloaded")
        _check(p.url)
        return _text(p)


def fill(label, value, submit=False):
    with _lock:
        p = _page()
        loc = p.get_by_label(label).first if p.get_by_label(label).count() else p.get_by_placeholder(label).first
        if (loc.get_attribute("type") or "").lower() == "password" or "pass" in (loc.get_attribute("autocomplete") or ""):
            return "Refused: the model does not type into password fields. Sign in yourself in the browser window."
        loc.fill(value)
        if submit:
            loc.press("Enter")
            p.wait_for_load_state("domcontentloaded")
        return _text(p)


def close():
    with _lock:
        if _state["ctx"] is not None:
            _state["ctx"].close()
            _state["pw"].stop()
            _state.update(pw=None, ctx=None, page=None)


TOOLS = [
    {"type": "function", "function": {"name": "browser_open", "description": "Open a URL in the local browser (with the user's saved sign-ins) and return the page text and links.",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "browser_read", "description": "Return the current page's text and links.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "browser_click", "description": "Click the first element showing this text, then return the new page.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "browser_fill", "description": "Type into a form field found by its label or placeholder (never password fields); optionally press Enter.",
     "parameters": {"type": "object", "properties": {"label": {"type": "string"}, "value": {"type": "string"}, "submit": {"type": "boolean"}}, "required": ["label", "value"]}}},
]

# Playwright's sync API must stay on one thread: run every browser call through this worker.
import queue  # noqa: E402

_q = queue.Queue()


def _worker():
    while True:
        fn, args, box, ev = _q.get()
        try:
            box["r"] = fn(*args)
        except Exception as e:
            box["r"] = f"Browser error: {type(e).__name__}: {e}"
        ev.set()


threading.Thread(target=_worker, daemon=True).start()


def call(fn, *args, timeout=120):
    box, ev = {}, threading.Event()
    _q.put((fn, args, box, ev))
    ev.wait(timeout)
    return box.get("r", "Browser timed out")


def run(name, a):
    if name == "browser_open":
        return call(open_url, a["url"])
    if name == "browser_read":
        return call(read)
    if name == "browser_click":
        return call(click, a["text"])
    if name == "browser_fill":
        return call(fill, a["label"], a["value"], bool(a.get("submit")))
    raise KeyError(name)
