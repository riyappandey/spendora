import json, pathlib

SKIP = {".git", ".venv", "venv", "__pycache__", ".pytest_cache",
        "tests", "scripts", "docs", "netlify", "node_modules"}
files = {}
for p in sorted(pathlib.Path(".").rglob("*")):
    if p.is_dir() or any(part in SKIP for part in p.parts):
        continue
    if p.suffix in {".py", ".csv"}:
        files[p.as_posix()] = {"url": p.as_posix()}

config = {
    "entrypoint": "app.py",
    "requirements": ["pandas", "numpy", "scikit-learn", "altair"],
    "streamlitConfig": {
        "theme.base": "dark",
        "theme.primaryColor": "#7C3AED",
        "theme.backgroundColor": "#09090F",
        "theme.secondaryBackgroundColor": "#151520",
        "theme.textColor": "#FFFFFF",
    },
    "files": files,
}

V = "latest"
html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Spendora - AI Financial Intelligence</title>
<link rel="stylesheet" href="https://unpkg.com/@stlite/mountable/build/stlite.css"/>
</head><body><div id="root"></div>
<script src="https://unpkg.com/@stlite/mountable/build/stlite.js"></script>
<script>stlite.mount({json.dumps(config)}, document.getElementById("root"));</script>
</body></html>"""
pathlib.Path("index.html").write_text(html, encoding="utf-8")
print("index.html written with", len(files), "files")