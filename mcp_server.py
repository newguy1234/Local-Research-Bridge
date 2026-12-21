"""Local Research Bridge as an MCP server: any MCP client (Claude Code, Claude Desktop, Cursor, VS Code, LM Studio,
Open WebUI, another agent) gets the same paper tools the app's own models use, with the same guard rails.

Run:
    python mcp_server.py              # stdio (what desktop clients start themselves)
    python mcp_server.py --http 8792  # streamable HTTP at http://127.0.0.1:8792/mcp (clients that connect by URL)
    python mcp_server.py --list       # print the tools and exit
Setup for each client: MCP.md.

One source of truth: tool names, descriptions and JSON schemas come from the app's own modules (app.BUILTIN, reader,
discover, library_graph, kg), and every call goes through app.run_tool, so the guard applies (PhD/university work is
never shown, writes only into the paper library, at most 25 library adds and 12 PDF downloads per server run).
File-editing and shell tools are not exposed."""
import argparse
import contextlib
import json
import os
import sys
import threading
import urllib.request

with contextlib.redirect_stdout(sys.stderr):  # nothing may reach stdout before the MCP handshake
    import anyio
    import mcp.types as T
    from mcp.server.lowlevel import Server

    import app
    import discover
    import guard
    import kg
    import library_graph
    import rag
    import reader

NAME = "local-research-bridge"
EXPOSED = ["search_papers", "paper_reader", "read_paper", "library_add", "discover_papers", "fetch_pdf", "library_map",
           "kg_query", "kg_add", "search_files", "read_file", "list_dir"]
READ_ONLY = {"search_papers", "paper_reader", "read_paper", "library_map", "kg_query", "search_files", "read_file", "list_dir",
             "list_local_models", "discover_papers"}
OPEN_WORLD = {"discover_papers", "fetch_pdf"}  # these reach the internet (arXiv, OpenAlex, open-access PDF hosts)

GUIDE = f"""Local Research Bridge: the user's shared research paper library ({guard.LIBRARY}) and tools to find, read and record papers.
Workflow that works:
1. search_papers first: the library may already hold the paper, its summary and findings.
2. Read before you claim: paper_reader with mode "outline", then "section", "figures", "tables" or "find" for exact
   numbers, quotes and page numbers. read_paper gives the library record and the start of the text.
3. discover_papers (arXiv + OpenAlex) for papers not in the library; fetch_pdf saves an open-access PDF into it.
4. library_add records every paper you actually read (summary at least 80 characters, findings only from the text).
5. library_map shows the topics of the library and their links; kg_query / kg_add read and extend the knowledge graph
   (only facts with a source).
Cite papers by their library id or arXiv id. Never invent a finding; mark anything you did not check [UNVERIFIED].
University/PhD work is never shown. Writes go only to the paper library and the knowledge graph."""

LOCAL_MODEL_TOOLS = [
    {"type": "function", "function": {"name": "list_local_models", "description": "Ollama models installed on this machine, with size in GB.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "ask_local_model", "description": "Send one prompt to a local Ollama model and return its answer "
                                      "(free, private; good for drafts, summaries, translations, labelling and second opinions).",
                                      "parameters": {"type": "object", "properties": {
                                          "prompt": {"type": "string"},
                                          "model": {"type": "string", "description": f"default {app.DEFAULT_MODEL}"},
                                          "think": {"type": "boolean", "description": "let a thinking model think first (slower)"},
                                          "max_tokens": {"type": "integer", "description": "default 1500"}},
                                          "required": ["prompt"]}}},
]


def schemas():
    """{name: (description, input schema)} from the app's own tool lists."""
    out = {}
    for t in app.BUILTIN + reader.TOOLS + discover.TOOLS + library_graph.TOOLS + kg.TOOLS + LOCAL_MODEL_TOOLS:
        f = t["function"]
        if f["name"] in EXPOSED or f["name"] in ("list_local_models", "ask_local_model"):
            out[f["name"]] = (f.get("description", ""), f.get("parameters") or {"type": "object", "properties": {}})
    return out


OPTS = {"model": os.environ.get("MCP_CLIENT_NAME", "an MCP client"), "via": "mcp"}  # persists: per-run limits count across calls
_ready = threading.Lock()
_loaded = {"v": False}


def _ensure_index():
    with _ready:
        if not _loaded["v"]:
            app.build_index()
            _loaded["v"] = True


def ask_local_model(a):
    model = a.get("model") or app.DEFAULT_MODEL
    gpu = app.place(model, "auto", 8192)
    think = ("medium" if a.get("think") else "low") if app.is_glimmer(model) else bool(a.get("think"))
    req = {"model": model, "messages": [{"role": "user", "content": a["prompt"]}], "stream": False, "think": think,
           "keep_alive": app.keep_alive(), "options": {"num_ctx": 32768 if app.is_glimmer(model) else 8192, "num_predict": int(a.get("max_tokens") or 1500), **app.glimmer_sampling(model), **({} if gpu else {"num_gpu": 0})}}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(app.OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=900))
    except urllib.error.HTTPError as e:  # model without thinking support: retry without it
        if "think" in e.read().decode("utf-8", "replace").lower():
            req.pop("think")
            r = json.load(urllib.request.urlopen(urllib.request.Request(app.OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                        {"Content-Type": "application/json"}), timeout=900))
        else:
            raise
    return r["message"]["content"]


def call(name, args):
    if name == "list_local_models":
        return "\n".join(f"{m['name']}  {m['size'] / 1e9:.1f} GB" for m in app.get("/api/tags")["models"])
    if name == "ask_local_model":
        return ask_local_model(args)
    if name in ("search_papers", "read_paper", "search_files"):
        _ensure_index()
    with contextlib.redirect_stdout(sys.stderr):
        return app.run_tool(name, args, OPTS)


def build_server():
    S = schemas()

    async def list_tools(ctx, params):
        tools = []
        for n, (desc, schema) in S.items():
            tools.append(T.Tool(name=n, description=desc, input_schema=schema,
                                annotations=T.ToolAnnotations(read_only_hint=n in READ_ONLY, destructive_hint=False,
                                                              open_world_hint=n in OPEN_WORLD)))
        return T.ListToolsResult(tools=tools)

    async def call_tool(ctx, params):
        if params.name not in S:
            return T.CallToolResult(content=[T.TextContent(type="text", text=f"Unknown tool {params.name}")], is_error=True)
        try:
            text = await anyio.to_thread.run_sync(call, params.name, dict(params.arguments or {}))
        except Exception as e:
            return T.CallToolResult(content=[T.TextContent(type="text", text=f"{type(e).__name__}: {e}")], is_error=True)
        bad = str(text).startswith(("Tool error", "Refused", "That path", "No such", "Not a folder"))
        return T.CallToolResult(content=[T.TextContent(type="text", text=str(text))], is_error=bad)

    async def list_resources(ctx, params):
        return T.ListResourcesResult(resources=[
            T.Resource(name="guide", title="How to use the research tools", uri="bridge://guide", mime_type="text/plain",
                       description="The workflow and rules for these tools; read it first."),
            T.Resource(name="library-stats", title="Paper library statistics", uri="bridge://library/stats", mime_type="text/plain",
                       description="How many papers and PDFs the library holds, and where it is.")])

    async def read_resource(ctx, params):
        uri = str(params.uri)
        if uri == "bridge://guide":
            text = GUIDE
        elif uri == "bridge://library/stats":
            f = guard.LIBRARY / "papers.jsonl"
            n = sum(1 for _ in f.open(encoding="utf-8")) if f.exists() else 0
            pdfs = len(list((guard.LIBRARY / "pdfs").glob("*.pdf"))) if (guard.LIBRARY / "pdfs").exists() else 0
            text = f"library: {guard.LIBRARY}\nrecords: {n} (university/PhD records are hidden from tools)\nPDFs: {pdfs}"
        else:
            raise ValueError(f"unknown resource {uri}")
        return T.ReadResourceResult(contents=[T.TextResourceContents(uri=uri, mime_type="text/plain", text=text)])

    async def list_prompts(ctx, params):
        return T.ListPromptsResult(prompts=[T.Prompt(
            name="research", title="Answer a research question from the library",
            description="Search the library, read the papers, answer with cited page numbers, record what was read.",
            arguments=[T.PromptArgument(name="question", description="the question", required=True)])])

    async def get_prompt(ctx, params):
        if params.name != "research":
            raise ValueError(f"unknown prompt {params.name}")
        q = (params.arguments or {}).get("question", "")
        return T.GetPromptResult(description="research workflow", messages=[T.PromptMessage(
            role="user", content=T.TextContent(type="text", text=f"{GUIDE}\n\nQuestion: {q}\n\nFollow the workflow: search, read the "
                                               "relevant sections, answer with page numbers, then record each paper you read with library_add."))])

    return Server(NAME, version="1.0", title="Local Research Bridge", instructions=GUIDE,
                  description="Paper library, paper reader, discovery and knowledge graph from the Local Research Bridge app.",
                  on_list_tools=list_tools, on_call_tool=call_tool, on_list_resources=list_resources,
                  on_read_resource=read_resource, on_list_prompts=list_prompts, on_get_prompt=get_prompt)


async def _stdio(server):
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--http", type=int, nargs="?", const=8792, help="serve streamable HTTP on this port (default 8792)")
    ap.add_argument("--list", action="store_true", help="print the tools and exit")
    a = ap.parse_args()
    if a.list:
        for n, (d, s) in schemas().items():
            print(f"{n:18} {d[:100]}")
        return
    server = build_server()
    if a.http:
        import uvicorn
        uvicorn.run(server.streamable_http_app(host="127.0.0.1"), host="127.0.0.1", port=a.http, log_level="warning")
    else:
        anyio.run(_stdio, server)


if __name__ == "__main__":
    main()
