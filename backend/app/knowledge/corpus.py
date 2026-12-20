"""Repair-manual documents shared by the ingestion script and the built-in (no-Bedrock) search index.

A document is `(file name, markdown body, metadata attributes)`; metadata is written as a
`<name>.metadata.json` sidecar ({"metadataAttributes": {...}}) next to the Markdown file.
"""

from __future__ import annotations

import json
import re

from app.knowledge import load_kb

LICENSE = "CC BY-NC-SA 3.0"
Doc = tuple[str, str, dict]  # (file name, markdown body, metadata attributes)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "doc"


def sidecar(attrs: dict) -> str:
    """Bedrock KB metadata file for one document."""
    return json.dumps({"metadataAttributes": {k: v for k, v in attrs.items() if v}}, ensure_ascii=False, indent=1)


# ---- iFixit ----------------------------------------------------------------------

def _names(items) -> list[str]:
    out = []
    for i in items or []:
        out.append(str(i.get("text") or i.get("name") or i.get("type") or "").strip() if isinstance(i, dict) else str(i).strip())
    return [n for n in out if n]


def ifixit_doc(g: dict) -> Doc | None:
    """iFixit guide JSON -> (filename, markdown, metadata). None when it has no usable steps."""
    steps = []
    for st in g.get("steps") or []:
        text = " ".join(t for t in ((ln.get("text_raw") or "").strip() for ln in st.get("lines") or []) if t)
        if text:
            steps.append(text)
    title = (g.get("title") or "").strip()
    if not (title and steps):
        return None
    device = (g.get("category") or g.get("device") or "").strip()
    if device and device.lower() not in title.lower():
        title = f"{device} {title}"  # "Keyboard" alone says nothing in retrieval or the PDF's sources
    url = g.get("url") or ""
    out = [f"# {title}", ""]
    if device:
        out.append(f"Device / category: {device}")
    if g.get("difficulty"):
        out.append(f"Difficulty: {g['difficulty']}")
    if tools := _names(g.get("tools")):
        out.append("Tools: " + ", ".join(tools))
    if parts := _names(g.get("parts")):
        out.append("Parts: " + ", ".join(parts))
    out += ["", "## Steps", ""] + [f"{i}. {t}" for i, t in enumerate(steps, 1)]
    out += ["", f"Source: {url}", f"License: iFixit, {LICENSE}"]
    name = f"ifixit-{g.get('guideid', '')}-{slug(title)}.md"
    return name, "\n".join(out) + "\n", {"title": title, "source_url": url, "source": "ifixit",
                                         "license": LICENSE, "device": device}


# ---- curated playbooks ---------------------------------------------------------------

def playbook_docs() -> list[Doc]:
    docs = []
    for d in load_kb().values():
        for f in d.faults.values():
            if not f.steps:
                continue
            title = f"{d.label}: {f.label}"
            body = [f"# {title}", ""]
            if d.aliases:
                body.append(f"Also known as: {', '.join(d.aliases)}")
            if f.symptoms:
                body.append(f"Symptoms: {', '.join(f.symptoms)}")
            if f.tools:
                body.append(f"Tools: {', '.join(f.tools)}")
            body += ["", "## Steps", ""] + [f"{i}. {s}" for i, s in enumerate(f.steps, 1)]
            docs.append((f"playbook-{d.key}-{f.key}.md", "\n".join(body) + "\n",
                         {"title": title, "source": "playbook", "device": d.label}))
    return docs
