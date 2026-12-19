"""Hard guardrails, enforced in code (the model cannot talk its way past them).

Read:  Documents\\GitHub, the Claude paper library on OneDrive, this app's folder, and project folders.
Write: the active project's folder, the Claude paper library, and this app's own folder (self-editing).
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
DEFAULT_LIBRARY = HOME / "OneDrive" / "ClaudePaperLibrary"
SETTINGS = Path(__file__).resolve().parent / "data" / "settings.json"


def library_path():
    """The paper library folder (Settings > Paper library); default OneDrive ClaudePaperLibrary."""
    import json as _j
    try:
        p = _j.loads(SETTINGS.read_text(encoding="utf-8")).get("library")
        if p:
            return Path(p)
    except (OSError, ValueError):
        pass
    return DEFAULT_LIBRARY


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
    return p == r or p.startswith(r.rstrip("\\/") + "\\")


def blocked(p):
    s = _norm(p)
    parts = re.split(r"[\\/]", s)
    if any(w in part for part in parts for w in BLOCK_WORDS):
        return "That path looks like university/PhD work, which this app never opens."
    onedrive = _norm(HOME / "OneDrive")
    if s.startswith(onedrive) and not _under(s, LIBRARY):
        return "On OneDrive only the Claude paper library is allowed."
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
    return False, f"Writing is allowed only in {where}, the Claude paper library and this app's own folder."


def command_ok(cmd):
    low = cmd.lower().replace("/", "\\")
    for w in BLOCK_WORDS:
        if w in low:
            return False, "The command mentions university/PhD work, which this app never touches."
    if "onedrive" in low and "claudepaperlibrary" not in low:
        return False, "On OneDrive only the Claude paper library is allowed."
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
    return ("Guardrails (enforced by the app): you may read Documents\\GitHub, the Claude paper library and your own app folder; "
            f"you may write only in {'the active project folder ' + f + ', ' if f else ''}the Claude paper library ({LIBRARY}) and your own app folder ({HERE}). "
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
