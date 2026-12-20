"""General web search, offered to the model only when the machine is online (checked, cached for 5 minutes) and the
run is not in offline mode. No API key: DuckDuckGo's HTML results. The rules for WHEN to search are in RULES."""
import html
import re
import socket
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Safari/605.1.15"}
_state = {"t": 0, "online": False}

RULES = """When to search the web (web_search, then study_source or browser_open on the best result):
- the question is about something recent or changing (news, releases, versions, prices, deadlines, people's current roles), or after your training data;
- the library and folders do not answer it (search_papers came back empty or flagged as a low match);
- the user asks for the latest, current or online sources, or to check a claim, a citation or a link;
- an error message or a library/API you do not know well.
Do NOT search for things the library or the user's files answer, for general knowledge you are sure of, or for private
material (never put the user's private file contents, names or data into a search query). Prefer primary sources
(papers, official docs, the project's own site) over blogs; give the URL of every web fact; say when results disagree."""
OFFLINE_RULE = "There is no internet connection right now: answer from the library, the user's files and what you know, and say plainly what you could not check online."


def online(max_age=300):
    if time.time() - _state["t"] < max_age:
        return _state["online"]
    ok = False
    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            with socket.create_connection((host, 53), timeout=2):
                ok = True
                break
        except OSError:
            continue
    _state.update(t=time.time(), online=ok)
    return ok


def search(query, k=8):
    """[{title, url, snippet}] from DuckDuckGo's HTML results."""
    url = "https://html.duckduckgo.com/html/"  # a form POST: a plain GET from Python gets a bot check (HTTP 202) instead of results
    raw = urllib.request.urlopen(urllib.request.Request(url, data=urllib.parse.urlencode({"q": query}).encode(),
                                                        headers=dict(UA, **{"Content-Type": "application/x-www-form-urlencoded", "Referer": url})),
                                 timeout=20).read().decode("utf-8", "replace")
    out = []
    strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()
    for block in raw.split('class="result__a"')[1:]:  # one block per result: its link, title and snippet
        m = re.match(r'(?s)[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block)
        if not m:
            continue
        sn = re.search(r'(?s)class="result__snippet"[^>]*>(.*?)</(?:a|div)>', block)
        href = html.unescape(m.group(1))
        q = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        href = q.get("uddg", [href])[0]  # DuckDuckGo wraps the target URL
        if "duckduckgo.com/y.js" in href:  # ads
            continue
        out.append({"title": strip(m.group(2))[:200], "url": href, "snippet": strip(sn.group(1) if sn else "")[:300]})
        if len(out) >= k:
            break
    return out


def fmt(results):
    if not results:
        return "No web results."
    return "\n\n".join(f"[{i + 1}] {r['title']}\n{r['url']}\n{r['snippet']}" for i, r in enumerate(results))


TOOLS = [
    {"type": "function", "function": {"name": "web_search", "description": "Search the web (titles, URLs, snippets). Use for recent or changing facts, things the library lacks, or to check a claim. Then read the best result with study_source (whole page) or browser_open. Never put private data in the query.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "description": "results, default 8"}}, "required": ["query"]}}},
]
