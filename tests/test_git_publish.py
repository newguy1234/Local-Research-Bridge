"""i024: the GitHub publish button must never stage private text."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import git_publish as gp

PRIVATE = ["data/chats/chat1.json", "data/memory.md", "data/goals/g/journal.md",
           "index/papers.idx", "papers/smith2024.pdf", "notes.pdf",
           "app.py.bak-20261221-wave5", "bridge.log", ".env", ".env.local",
           "my_secret.txt", "credentials.json", "key.pem", "id_rsa",
           "private_filters.json", "mcp_servers.json", "conversations/export.md",
           "chats/2026-12-21.md", ".venv/lib/x.py", "__pycache__/app.pyc",
           "browser_profile/cookies", "chat_export.json"]
SOURCE = ["app.py", "index.html", "README.md", "git_publish.py", ".gitignore",
          "tests/test_git_publish.py", "docs/guide.md", "skills/abstract/SKILL.md",
          "harnesses/coder.json", "edge_extension/popup.js", "paper_atlas/app.py",
          ".github/workflows/tests.yml", "requirements.txt"]

def test_private_paths_excluded():
    for p in PRIVATE:
        assert gp.private_reason(p), p
        assert not gp.allowlisted(p), p

def test_source_paths_included():
    for p in SOURCE:
        assert not gp.private_reason(p), p
        assert gp.allowlisted(p), p

def test_classify():
    inc, exc, blocked = gp.classify([
        (" M", "app.py"), ("??", "new_module.py"), ("??", "data/chats/x.json"),
        ("??", "random.bin"), (" M", "mcp_servers.json"), ("A ", "tests/test_x.py")])
    assert inc == ["app.py", "new_module.py", "tests/test_x.py"], inc
    assert {e["path"] for e in exc} == {"data/chats/x.json", "random.bin"}, exc
    assert [b["path"] for b in blocked] == ["mcp_servers.json"], blocked

def test_memory_py_is_source_not_private():
    assert not gp.private_reason("memory.py") and gp.allowlisted("memory.py")

if __name__ == "__main__":
    test_private_paths_excluded(); test_source_paths_included()
    test_classify(); test_memory_py_is_source_not_private()
    print("test_git_publish 4/4")
