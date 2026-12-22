"""One-click private backup / restore (i076, hardened i092).

One zip in data/backups/ holding everything personal the app keeps on disk:
chats + UI settings (sent by the page, which is where they live), memory,
profile, goals, timers, improvements, settings, projects and task results.
Backups are private by construction: data/ is git-ignored, the publish button
hard-excludes data/, backups/ and *.zip, and secrets (mcp_servers.json, .env,
keys) are never put in a backup. Restoring validates the manifest, refuses
paths outside data/ (zip-slip), verifies every file's sha256 against the
manifest BEFORE writing anything (a damaged or tampered backup restores
nothing at all), writes each file atomically, and first saves a pre-restore
backup of the current data so a restore can itself be undone. verify_backup()
runs the same checks without restoring. tests/test_i091_i092.py proves the
round-trip into an empty folder, file for file.
"""
import hashlib
import json
import os
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKUP_DIR = HERE / "data" / "backups"
# Never backed up: browser/webview profiles (passwords, huge), terminal scratch,
# temp folders, logs, nested backups, and anything secret-shaped.
SKIP_DIRS = {"backups", "browser_profile", "webview", "terminal", "__pycache__"}
SKIP_NAME = re.compile(r"(^\.env($|\.)|secret|credential|private_filters?|^mcp_servers\.json$|"
                       r"\.pem$|\.key$|\.p12$|^id_rsa|\.log$|\.zip$|\.bak(-|$))", re.I)
MANIFEST = "backup-manifest.json"
UI_STATE = "ui-state.json"  # chats + page settings, supplied by index.html


def _files(root):
    """(arcname, path) for every personal file under root/data plus folders.json."""
    root = Path(root)
    out = []
    data = root / "data"
    if data.is_dir():
        for p in sorted(data.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in SKIP_DIRS or part.startswith("tmp") for part in rel.parts[1:-1]):
                continue
            if SKIP_NAME.search(p.name):
                continue
            out.append((rel.as_posix(), p))
    folders = root / "folders.json"  # searched-folders setting (user paths: private)
    if folders.is_file():
        out.append(("folders.json", folders))
    return out


def _dirs(root):
    """Arcnames (trailing /) for directories under root/data, so empty folders
    (e.g. a goal with no files yet) survive a restore into an empty folder."""
    root = Path(root)
    data = root / "data"
    out = []
    if data.is_dir():
        for p in sorted(data.rglob("*")):
            if not p.is_dir():
                continue
            rel = p.relative_to(root)
            if any(part in SKIP_DIRS or part.startswith("tmp") for part in rel.parts[1:]):
                continue
            out.append(rel.as_posix() + "/")
    return out


def create_backup(root=None, ui_state=None, dest_dir=None, label="backup"):
    root = Path(root or HERE)
    dest = Path(dest_dir or (root / "data" / "backups"))
    dest.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = dest / f"local-research-bridge-{label}-{stamp}.zip"
    n = 1
    while path.exists():
        n += 1
        path = dest / f"local-research-bridge-{label}-{stamp}-{n}.zip"
    entries = []
    tmp = dest / (path.name + ".tmp-" + uuid.uuid4().hex[:8])  # i092: never a half-written backup
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for arc in _dirs(root):
            z.writestr(arc, "")
        for arc, p in _files(root):
            data = p.read_bytes()
            z.writestr(arc, data)
            entries.append({"path": arc, "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest()})
        if ui_state is not None:
            blob = json.dumps(ui_state, ensure_ascii=False).encode("utf-8")
            z.writestr(UI_STATE, blob)
            entries.append({"path": UI_STATE, "bytes": len(blob),
                            "sha256": hashlib.sha256(blob).hexdigest()})
        manifest = {"app": "Local Research Bridge", "kind": "private-backup", "version": 1,
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "files": entries,
                    "note": "Private: chats, memory, goals and settings. Never commit or push this file. "
                            "Secrets (mcp_servers.json, .env, keys) and browser profiles are not included."}
        z.writestr(MANIFEST, json.dumps(manifest, indent=1, ensure_ascii=False))
    os.replace(tmp, path)
    return {"ok": True, "path": str(path), "name": path.name, "files": len(entries),
            "bytes": path.stat().st_size,
            "message": f"Backup saved: {path.name} ({len(entries)} files, "
                       f"{path.stat().st_size // 1024} KB) in data/backups. It is private and never pushed."}


def list_backups(root=None, dest_dir=None):
    dest = Path(dest_dir or (Path(root or HERE) / "data" / "backups"))
    if not dest.is_dir():
        return []
    out = []
    for p in sorted(dest.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
        out.append({"name": p.name, "bytes": p.stat().st_size,
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")})
    return out


def _safe_arc(name):
    p = name.replace("\\", "/")
    if p.startswith("/") or ".." in p.split("/") or ":" in p.split("/")[0]:
        return ""
    if p == UI_STATE or p == "folders.json":
        return p
    if p.startswith("data/") and not SKIP_NAME.search(p.rsplit("/", 1)[-1]):
        if any(part in SKIP_DIRS or part.startswith("tmp") for part in p.split("/")[1:-1]):
            return ""
        return p
    return ""


def _read_verified(name, dest):
    """i092: read a backup fully and check it before anything is written.
    Returns (plan, ui_state, error): plan is [(arcname, bytes)] with every
    sha256 and size matching the manifest, no unlisted/duplicate/unsafe
    entries; on any problem error is set and plan is empty."""
    if Path(name).name != name or not name.endswith(".zip"):
        return [], None, "restore takes a backup file name from data/backups, not a path"
    path = dest / name
    if not path.is_file():
        return [], None, f"no backup named {name} in data/backups"
    try:
        z = zipfile.ZipFile(path)
        manifest = json.loads(z.read(MANIFEST))
    except Exception as e:
        return [], None, f"not a Local Research Bridge backup: {type(e).__name__}: {e}"
    if not isinstance(manifest, dict) or manifest.get("kind") != "private-backup":
        return [], None, "manifest does not say private-backup; refusing"
    listed = {}
    for e in manifest.get("files") or []:
        if isinstance(e, dict) and e.get("path"):
            listed[e["path"]] = e
    if not listed:
        return [], None, "backup manifest lists no files (or no checksums); refusing"
    names = [i.filename for i in z.infolist() if not i.is_dir()]
    if len(names) != len(set(names)):
        return [], None, "backup contains duplicate entries; refusing"
    plan, ui_state = [], None
    for arc in names:
        if arc == MANIFEST:
            continue
        if not _safe_arc(arc):
            return [], None, f"backup contains a path outside data/; refusing: {arc}"
        entry = listed.get(arc)
        if entry is None:
            return [], None, f"backup file {arc} is not in the manifest; refusing"
        try:
            data = z.read(arc)
        except Exception as e:
            return [], None, f"backup file {arc} cannot be read ({e}); nothing restored"
        if len(data) != entry.get("bytes") or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            return [], None, (f"checksum mismatch for {arc}: the backup is damaged or was "
                              "changed after creation; nothing was restored")
        if arc == UI_STATE:
            try:
                ui_state = json.loads(data)
            except ValueError:
                return [], None, "ui-state.json in the backup is not valid JSON; nothing restored"
        else:
            plan.append((arc, data))
    missing = [a for a in listed if a not in names]
    if missing:
        return [], None, "backup is missing files its manifest lists: " + ", ".join(missing[:8])
    return plan, ui_state, ""


def verify_backup(name, root=None, dest_dir=None):
    """i092: prove a backup is intact (manifest + every sha256) without restoring it."""
    root = Path(root or HERE)
    dest = Path(dest_dir or (root / "data" / "backups"))
    plan, ui_state, err = _read_verified(name, dest)
    if err:
        return {"ok": False, "error": err}
    total = sum(len(d) for _, d in plan)
    return {"ok": True, "name": name, "files": len(plan) + (1 if ui_state is not None else 0),
            "bytes": total,
            "message": f"{name} verified: {len(plan)} file(s), {total // 1024} KB, "
                       "every checksum matches the manifest."}


def restore_backup(name, root=None, dest_dir=None):
    """Restore a backup by file name from data/backups (no paths accepted).
    i092: the whole backup is checksum-verified before the first write, a
    pre-restore backup of current data is saved first, and each file lands
    atomically (tmp + os.replace), so an interrupted restore never leaves a
    half-written file. Returns the saved ui_state for the page."""
    root = Path(root or HERE)
    dest = Path(dest_dir or (root / "data" / "backups"))
    plan, ui_state, err = _read_verified(name, dest)
    if err:
        return {"ok": False, "error": err}
    pre = create_backup(root=root, dest_dir=dest, label="pre-restore")
    with zipfile.ZipFile(dest / name) as z:
        for info in z.infolist():
            if info.is_dir():
                arc = _safe_arc(info.filename.rstrip("/"))
                if arc and arc.startswith("data/"):
                    (root / arc).mkdir(parents=True, exist_ok=True)
    for arc, data in plan:
        target = root / arc
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp-" + uuid.uuid4().hex[:8])
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return {"ok": True, "restored": len(plan), "ui_state": ui_state,
            "pre_restore_backup": pre["name"],
            "message": f"Restored {len(plan)} files from {name} (all checksums verified). "
                       f"Your previous data was saved as {pre['name']} first. "
                       "Restart the app to pick up restored goals/timers/settings."}
