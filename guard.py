"""Hard guardrails, enforced in code (the model cannot talk its way past them).

Read:  Documents\\GitHub, the paper library on OneDrive, this app's folder, and project folders.
Write: the active project's folder, the paper library, and this app's own folder (self-editing).
Never: private work you name in data/private_filters.json (e.g. university or PhD projects), the rest of OneDrive,
       secrets files. Commands must run in a writable folder and must not name a blocked path.
Limitation: a shell command can still reach other paths indirectly (e.g. via variables); commands therefore need
approval in manual mode, and in auto mode any command that names a path outside the allowed roots is asked.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home()
GITHUB = HOME / "Documents" / "GitHub"
DEFAULT_LIBRARY = HOME / "OneDrive" / "PaperLibrary"
SETTINGS = Path(__file__).resolve().parent / "data" / "settings.json"


def _configured_library():
    try:
        p = json.loads(SETTINGS.read_text(encoding="utf-8")).get("library")
        return Path(p).expanduser() if p else None
    except (OSError, ValueError):
        return None


def _discover_library():
    """An existing library under OneDrive under an older folder name: any immediate
    subfolder holding papers.jsonl (the largest wins). Nothing is moved or renamed;
    the folder is used as-is until the user renames it or picks it in Settings."""
    parent = DEFAULT_LIBRARY.parent
    found = []
    try:
        for d in parent.iterdir():
            f = d / "papers.jsonl"
            if d.is_dir() and d != DEFAULT_LIBRARY and f.exists():
                found.append((f.stat().st_size, d))
    except OSError:
        pass
    return max(found)[1] if found else None


def library_path():
    """The paper library folder: Settings > Paper library if set, else the default
    OneDrive/PaperLibrary, else an existing library found under an older name."""
    return _configured_library() or (DEFAULT_LIBRARY if DEFAULT_LIBRARY.is_dir()
                                     else _discover_library() or DEFAULT_LIBRARY)


def default_library():
    """The default library: OneDrive/PaperLibrary, or the existing library found
    under an older name when PaperLibrary does not exist yet."""
    return DEFAULT_LIBRARY if DEFAULT_LIBRARY.is_dir() else _discover_library() or DEFAULT_LIBRARY


def library_status():
    """{path, default, exists, papers_file, legacy, warning} for Settings/UI (i078).
    A missing folder is a clear warning, never a silent empty library."""
    lib, configured = LIBRARY, _configured_library()
    legacy = configured is None and lib != DEFAULT_LIBRARY
    warning = ""
    if not lib.is_dir():
        warning = (f"Paper library folder not found: {lib}. No papers were moved or deleted. "
                   "Create that folder, or choose your existing library folder in "
                   "Settings > Paper library, then Save.")
    elif not (lib / "papers.jsonl").exists():
        warning = (f"Paper library folder {lib} has no papers.jsonl yet: it looks empty. "
                   "If your papers live elsewhere, choose that folder in Settings > Paper library.")
    elif legacy:
        warning = (f"Using your existing paper library at {lib} (found by its papers.jsonl). "
                   f"Nothing was moved. Rename it to {DEFAULT_LIBRARY.name} when convenient, "
                   "or save this path in Settings > Paper library to keep it as-is.")
    return {"path": str(lib), "default": str(DEFAULT_LIBRARY), "exists": lib.is_dir(),
            "papers_file": (lib / "papers.jsonl").exists(), "legacy": legacy, "warning": warning}


LIBRARY = library_path()
PROJECTS = HERE / "data" / "projects.json"

def _private_filters():
    """Your own private names (folders, library projects, tags) in data/private_filters.json, never committed:
    {"block_words": ["my_thesis_repo"], "private_projects": ["my-thesis"], "private_tags": ["my-topic"]}"""
    try:
        return json.loads((HERE / "data" / "private_filters.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_PF = _private_filters()
BLOCK_WORDS = ["phd", "university", "thesis", "dissertation", "coursework", "uni work", "lecture"] + [w.lower() for w in _PF.get("block_words", [])]
SECRET_FILES = re.compile(r"(\.env$|credentials|secret|token|\.pem$|\.key$|id_rsa|access_token|kaggle\.json)", re.I)


def _norm(p):
    return str(Path(p).expanduser().resolve()).lower()


def _under(p, root):
    p, r = _norm(p), _norm(root)
    # i050: separator follows the OS (a hard-coded "\\" refused every write on Linux/macOS)
    import os
    return p == r or p.startswith(r.rstrip("\\/") + os.sep)


def blocked(p):
    s = _norm(p)
    parts = re.split(r"[\\/]", s)
    if any(w in part for part in parts for w in BLOCK_WORDS):
        return "That path looks like university/PhD work, which this app never opens."
    onedrive = _norm(HOME / "OneDrive")
    if s.startswith(onedrive) and not _under(s, LIBRARY):
        return "On OneDrive only the paper library is allowed."
    if SECRET_FILES.search(Path(s).name):
        return "Secrets files are never opened."
    return None


def projects():
    return json.loads(PROJECTS.read_text(encoding="utf-8")) if PROJECTS.exists() else {}


def save_projects(ps):
    PROJECTS.write_text(json.dumps(ps, indent=1), encoding="utf-8")


def project_folder(name):
    p = projects().get(name or "")
    return p["folder"] if p else None


def read_roots(extra=()):
    return [GITHUB, LIBRARY, HERE] + [Path(p["folder"]) for p in projects().values()] + [Path(e) for e in extra]


def write_roots(project=None):
    r = [LIBRARY, HERE]
    f = project_folder(project)
    if f:
        r.insert(0, Path(f))
    return r


def can_read(p, extra=()):
    b = blocked(p)
    if b:
        return False, b
    if any(_under(p, r) for r in read_roots(extra)):
        return True, ""
    return False, "Outside the allowed folders (Documents\\GitHub, the paper library, this app, your projects)."


def can_write(p, project=None):
    b = blocked(p)
    if b:
        return False, b
    if any(_under(p, r) for r in write_roots(project)):
        return True, ""
    where = f"the project folder ({project_folder(project)})" if project_folder(project) else "a project folder (choose a project in the footer)"
    return False, f"Writing is allowed only in {where}, the paper library and this app's own folder."


def command_ok(cmd):
    low = cmd.lower().replace("/", "\\")
    for w in BLOCK_WORDS:
        if w in low:
            return False, "The command mentions university/PhD work, which this app never touches."
    if "onedrive" in low and LIBRARY.name.lower() not in low and str(LIBRARY).lower().replace("/", "\\") not in low:
        return False, "On OneDrive only the paper library is allowed."
    return True, ""


def names_outside(cmd, project=None):
    """True if the command names an absolute path outside the writable roots (then it is always asked)."""
    # an unquoted root with spaces was cut at its first space and refused: replace every writable root in the text first
    for r in sorted(map(str, write_roots(project)), key=len, reverse=True):
        cmd = re.sub(re.escape(r.rstrip("\\")), "ROOT", cmd, flags=re.I)
    for m in re.findall(r"[a-zA-Z]:\\[^\s'\";|]+", cmd):
        if not any(_under(m, r) for r in write_roots(project)):
            return True
    return False


def describe(project=None):
    f = project_folder(project)
    return ("Guardrails (enforced by the app): you may read Documents\\GitHub, the paper library and your own app folder; "
            f"you may write only in {'the active project folder ' + f + ', ' if f else ''}the paper library ({LIBRARY}) and your own app folder ({HERE}). "
            "Never open, search or mention university/PhD work (the names in data/private_filters.json). If a tool refuses a path, do not try another route to it.")


# ---------- papers of university/PhD work in the shared library: hidden from the agent ----------
PRIVATE_PROJECTS = ("phd", "thesis", "university") + tuple(w.lower() for w in _PF.get("private_projects", []))
PRIVATE_TAGS = {w.lower() for w in _PF.get("private_tags", [])}


def private_paper(r):
    """True for a library record that belongs to university/PhD work (never shown to the agent)."""
    if any(any(w in (p or "").lower() for w in PRIVATE_PROJECTS) for p in r.get("projects") or []):
        return True
    return bool(PRIVATE_TAGS & {(t or "").lower() for t in r.get("tags") or []})


_priv_pdfs = {"t": 0, "set": set()}


def private_pdf(path):
    """True if a PDF path is the library copy of a private paper (cached, refreshed every 10 minutes)."""
    import json as _j
    import time as _t
    if _t.time() - _priv_pdfs["t"] > 600:
        s = set()
        f = LIBRARY / "papers.jsonl"
        if f.exists():
            for line in f.open(encoding="utf-8"):
                try:
                    r = _j.loads(line)
                except ValueError:
                    continue
                if private_paper(r):
                    for p in [r.get("library_pdf")] + list(r.get("pdf_paths") or []):
                        if p:
                            s.add(str(Path(p)).lower())
        _priv_pdfs.update(t=_t.time(), set=s)
    return str(Path(path)).lower() in _priv_pdfs["set"]


def set_library(path):
    """Change the library folder. Returns an error string or ''. Callers update the other modules (app.apply_library)."""
    import json as _j
    global LIBRARY
    p = Path(str(path).strip().strip('"')).expanduser()
    if not p.is_dir():
        return f"not a folder: {p}"
    b = blocked(str(p))
    if b:
        return b
    cfg = {}
    try:
        cfg = _j.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    cfg["library"] = str(p.resolve())
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(_j.dumps(cfg, indent=1), encoding="utf-8")
    LIBRARY = p.resolve()
    _priv_pdfs["t"] = 0
    return ""


# i047: risky commands matched as WHOLE commands at command position only,
# never as substrings (--model, information, confirm, primary, river pass;
# irm|iex, Invoke-RestMethod, ri -Recurse, del, format D: are caught).
_CMD_POS = r"(?:^|[;|&({]\s*|&&\s*|\|\|\s*|\$\(\s*|\bpowershell(?:\.exe)?\s+(?:-\w+\s+)*|\bcmd(?:\.exe)?\s+/c\s+|&\s+)"
RISKY_RE = re.compile(r"(?i)" + _CMD_POS + r"(?:"
    r"curl(?:\.exe)?(?=[\s\"']|$)|wget(?:\.exe)?(?=[\s\"']|$)|"
    r"invoke-webrequest\b|iwr(?=[\s\"'(]|$)|invoke-restmethod\b|irm(?=[\s\"'(]|$)|"
    r"invoke-expression\b|iex(?=[\s\"'($]|$)|"
    r"pip3?(?:\.exe)?\s+install\b|python(?:\.exe)?\s+-m\s+pip\s+install\b|"
    r"git(?:\.exe)?\s+(?:clone|pull|push|fetch)\b|"
    r"remove-item\b|ri\b[^;|&]*\s-recurse\b|rm(?=[\s\"'])|del(?=[\s/\"'])|erase(?=[\s\"'])|"
    r"rmdir\b|rd\s+/s\b|format\s+[a-z]:|shutdown(?:\.exe)?\b|stop-computer\b|"
    r"set-executionpolicy\b|reg\s+(?:add|delete|import)\b)")

def risky_command(cmd):
    return bool(RISKY_RE.search(str(cmd or "")))
