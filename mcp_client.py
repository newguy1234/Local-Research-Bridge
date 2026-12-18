"""Connect to MCP servers listed in mcp_servers.json (stdio) and offer their tools to the local model.

mcp_servers.json:
{"servers": {"name": {"command": "path/to/exe", "args": ["..."], "env": {}, "enabled": true}}}
"""
import asyncio
import json
import threading
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
CFG = HERE / "mcp_servers.json"


class MCPHub:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.sessions, self.tools, self.errors, self._stops = {}, {}, {}, []

    def config(self):
        if not CFG.exists():
            CFG.write_text(json.dumps({"servers": {}}, indent=1), encoding="utf-8")
        return json.loads(CFG.read_text(encoding="utf-8")).get("servers", {})

    async def _serve(self, name, spec, ready):
        try:
            params = StdioServerParameters(command=spec["command"], args=spec.get("args", []), env=spec.get("env") or None,
                                           cwd=spec.get("cwd"))
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    lst = await s.list_tools()
                    self.sessions[name] = s
                    for t in lst.tools:
                        self.tools[f"{name}__{t.name}"] = (name, t)
                    ready.set()
                    stop = asyncio.Event()
                    self._stops.append(stop)
                    await stop.wait()
        except Exception as e:  # report, don't crash the app
            self.errors[name] = f"{type(e).__name__}: {e}"
            ready.set()

    def start(self, timeout=60):
        for name, spec in self.config().items():
            if not spec.get("enabled", True) or name in self.sessions:
                continue
            ready = threading.Event()
            asyncio.run_coroutine_threadsafe(self._serve(name, spec, ready), self.loop)
            ready.wait(timeout)
            if name not in self.sessions and name not in self.errors:
                self.errors[name] = "did not start in time"

    def ollama_tools(self):
        out = []
        for full, (_, t) in self.tools.items():
            out.append({"type": "function", "function": {
                "name": full, "description": (t.description or "")[:1000],
                "parameters": t.inputSchema or {"type": "object", "properties": {}}}})
        return out

    def call(self, full, args, timeout=300):
        server, t = self.tools[full]
        fut = asyncio.run_coroutine_threadsafe(self.sessions[server].call_tool(t.name, args or {}), self.loop)
        res = fut.result(timeout)
        parts = []
        for c in getattr(res, "content", []) or []:
            parts.append(getattr(c, "text", None) or str(c))
        return "\n".join(parts) or str(res)

    def status(self):
        return {"connected": sorted(self.sessions), "tools": sorted(self.tools), "errors": self.errors}
