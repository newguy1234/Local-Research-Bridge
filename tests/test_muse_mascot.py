from pathlib import Path
root=Path(__file__).resolve().parent.parent
idx=(root/'index.html').read_text(encoding='utf-8',errors='ignore')
app=(root/'app.py').read_text(encoding='utf-8',errors='ignore')
gp=(root/'git_publish.py').read_text()
ds=(root/'desktop_shortcut.py').read_text()
png=(root/'assets'/'muse.png').read_bytes()
ico=(root/'muse.ico').read_bytes()
checks=[
 ('no anthropic/claude branding', 'anthropic' not in idx.lower() and 'claude' not in idx.lower()),
 ('no old spark logo', '✻' not in idx),
 ('mascot png real PNG', png[:8]==b'\x89PNG\r\n\x1a\n' and len(png)>1000),
 ('mascot 192 png', (root/'assets'/'muse-192.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'),
 ('muse ico real ICO', ico[:4]==b'\x00\x00\x01\x00' and len(ico)>1000),
 ('header mascot png', 'class="brand"><img src="/assets/muse.png?v=4"' in idx),
 ('side mascot png', 'id="museMascot"' in idx and 'cute little dude' in idx and '/assets/muse.png?v=4' in idx),
 ('no webp refs in index', 'muse.webp' not in idx),
 ('working animation', '@keyframes museBob' in idx and '#museMascot.working' in idx),
 ('status tied', "gs.some(g=>['running','waiting_job','queued']" in idx),
 ('app serves png mime', '"/assets/muse.png"' in app and '"image/png"' in app and '"/muse.ico"' in app),
 ('shortcut uses muse.ico cache-bust', "'muse.ico'" in ds and 'IconLocation = "$icon,0"' in ds),
 ('square aspect locked', 'aspect-ratio:1/1' in idx and 'object-fit:cover' in idx and 'width="64" height="64"' in idx),
 ('stale shortcut rewritten', 'shortcut_icon_stale' in ds and 'muse.ico' in ds),
 ('git allowlist assets/png/ico', '"assets"' in gp and '".png"' in gp and '".ico"' in gp),
]
for name,ok in checks: print(('PASS' if ok else 'FAIL'),name)
assert all(ok for _,ok in checks)
print(f"{len(checks)}/{len(checks)} mascot checks pass")
