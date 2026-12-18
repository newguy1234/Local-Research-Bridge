# Local Research Bridge as an MCP server

`mcp_server.py` gives any MCP client (Claude Code, Claude Desktop, Cursor, VS Code, LM Studio, Open WebUI, another agent)
the same paper tools the app's own models use, under the same rules. The names, descriptions and parameters come from
the app's own tool definitions, and every call runs through the app's guard, so all clients see one consistent toolset.

## What a client gets

| Tool | What it does | Writes? |
|---|---|---|
| `search_papers` | search the shared paper library (titles, summaries, findings, notes) | no |
| `read_paper` | a paper's library record plus the start of its PDF text | no |
| `paper_reader` | read a PDF like a researcher: `outline`, `section`, `pages`, `figures`, `tables`, `table_view`, `find`; `path` may be a PDF path or a library/arXiv id or DOI | no |
| `library_add` | record a paper you read (summary ≥ 80 characters, findings only from the text) | library |
| `discover_papers` | search arXiv and OpenAlex for new papers, marking those already in the library | no (internet) |
| `fetch_pdf` | save an open-access PDF (arXiv, ACL Anthology, OpenReview, PMC, PMLR, NeurIPS, JMLR) into the library | library (internet) |
| `library_map` | topics of the library, their neighbours and thin areas | no |
| `kg_query`, `kg_add` | read and extend the knowledge graph (facts with a source only) | graph |
| `search_files`, `read_file`, `list_dir` | the folders added in the app | no |
| `list_local_models`, `ask_local_model` | the Ollama models on this machine | no |

Also exposed:
- a guide resource (`bridge://guide`);
- library statistics (`bridge://library/stats`);
- a `research` prompt that walks a client through search → read → answer with page numbers → record.

Guard rails (same as inside the app):
- University/PhD records and PDFs are never shown.
- Writes go only to the paper library and the knowledge graph.
- Each server run allows at most 25 library adds and 12 PDF downloads.
- PDFs come only from the open-access hosts listed above.
- File-editing and shell tools are not exposed.

## Connect a client

The server runs with the app's own Python. Paths on this machine:

- Python: `C:\path\to\Local Research Bridge\.venv\Scripts\python.exe`
- Server: `C:\path\to\Local Research Bridge\mcp_server.py`

**Claude Code** (once, in a terminal; `--scope user` makes it available in every project):

```powershell
claude mcp add --scope user local-research-bridge -- "C:\path\to\Local Research Bridge\.venv\Scripts\python.exe" "C:\path\to\Local Research Bridge\mcp_server.py"
```

**Clients configured with a JSON file:** Claude Desktop (`claude_desktop_config.json`), Cursor (`mcp.json`), LM Studio (`mcp.json`) and most others use this shape:

```json
{
  "mcpServers": {
    "local-research-bridge": {
      "command": "C:\\path\\to\\Local Research Bridge\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\Local Research Bridge\\mcp_server.py"]
    }
  }
}
```

VS Code's `.vscode/mcp.json` uses `"servers"` instead of `"mcpServers"`, and each entry also needs `"type": "stdio"`.

**Clients that connect by URL** (Open WebUI and other web clients): start the server over HTTP, then give the client the URL `http://127.0.0.1:8792/mcp`.

```powershell
& "C:\path\to\Local Research Bridge\.venv\Scripts\python.exe" "C:\path\to\Local Research Bridge\mcp_server.py" --http 8792
```

It listens on 127.0.0.1 only, so other machines can't reach it.

**Check it:** `python mcp_server.py --list` prints the tools.

## Tested (2026-12-18)

The server was tested with the official MCP Python client over both stdio and HTTP. In those tests:
- The client listed 14 tools, read the guide resource and got the prompt.
- `search_papers` found the speculative-decoding paper.
- `paper_reader` with `path: "2211.17192"` returned the outline, and with `mode: "find"` found "3.4X" on page 6.
- `read_file` on a PhD path was refused.
- `library_map` answered over HTTP.
