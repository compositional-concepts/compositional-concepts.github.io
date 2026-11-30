"""Make a single-file preview of docs/index.html with every asset inlined as a data URI,
so it can be published as a private artifact before the site goes live."""
import base64
import mimetypes
import os
import re
import sys

docs = sys.argv[1]
out = sys.argv[2]
html = open(os.path.join(docs, "index.html")).read()
# publish-skeleton friendly: drop doctype/html/head/body wrappers, keep title/meta/style/content
html = re.sub(r"<!doctype html>\s*<html[^>]*>\s*<head>\s*<meta charset=\"utf-8\">\s*<meta name=\"viewport\"[^>]*>\s*", "", html, flags=re.I)
html = html.replace("</head>\n<body>", "").replace("</body>\n</html>", "")


def datauri(path):
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def sub(m):
    attr, rel = m.group(1), m.group(2)
    p = os.path.join(docs, rel)
    if rel.endswith(".pdf") or not os.path.exists(p):
        return m.group(0)
    return f'{attr}="{datauri(p)}"'


html = re.sub(r'(src|href|poster)="(assets/[^"]+)"', sub, html)
# JS gallery paths are JSON strings
def subjs(m):
    rel = m.group(1); p = os.path.join(docs, rel)
    return f'"{datauri(p)}"' if os.path.exists(p) else m.group(0)
html = re.sub(r'"(assets/[^"]+\.mp4)"', subjs, html)
open(out, "w").write(html)
print("preview", out, round(len(html) / 1e6, 1), "MB")
