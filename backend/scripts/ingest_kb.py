"""Build the repair-manual corpus for the Bedrock Knowledge Base and (optionally) sync it.

Sources: iFixit guides (public API, CC BY-NC-SA 3.0), our curated playbooks, and local manufacturer PDFs.
Each document gets a `<name>.metadata.json` sidecar so retrieved passages carry title / URL / licence.

  python scripts/ingest_kb.py --playbooks --ifixit keyboard "mixer grinder" --bucket my-bucket
  python scripts/ingest_kb.py --ifixit --out ./kb-docs --dry-run     # write locally, no AWS
  python scripts/ingest_kb.py --playbooks --sync --kb-id ABC --data-source-id XYZ
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IFIXIT = "https://www.ifixit.com/api/2.0"
UA = "JugaadFixer-KB-Ingest/1.0 (AWS Winter Hacks hackathon; repair assistant)"
LICENSE = "CC BY-NC-SA 3.0"
DEFAULT_ITEMS = [
    "keyboard", "laptop", "smartphone", "mixer grinder", "ceiling fan", "table fan", "pressure cooker", "iron",
    "kettle", "induction cooktop", "washing machine", "refrigerator", "bicycle", "tap", "chair", "zipper",
    "headphones", "TV remote", "router", "power bank", "toaster", "water purifier", "geyser", "air cooler",
    "gas stove",
]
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


def _get(c: httpx.Client, url: str, **params) -> dict | None:
    """Polite GET: retries on 429/5xx with exponential backoff."""
    for attempt in range(4):
        try:
            r = c.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                return None
        except httpx.HTTPError:
            pass
        time.sleep(2 ** attempt)
    return None


def fetch_ifixit(queries: list[str], per_item: int, delay: float = 0.5) -> list[Doc]:
    docs: list[Doc] = []
    seen: set = set()
    with httpx.Client(headers={"User-Agent": UA}) as c:
        for q in queries:
            res = _get(c, f"{IFIXIT}/search/{q}", filter="guide", limit=per_item) or {}
            time.sleep(delay)
            for hit in res.get("results") or []:
                gid = hit.get("guideid")
                if not gid or gid in seen:
                    continue
                seen.add(gid)
                g = _get(c, f"{IFIXIT}/guides/{gid}")
                time.sleep(delay)
                if g and (d := ifixit_doc(g)):
                    docs.append(d)
            print(f"ifixit '{q}': {len(docs)} guides so far")
    return docs


# ---- playbooks / local manuals -------------------------------------------------------

def playbook_docs() -> list[Doc]:
    from app.knowledge import load_kb
    docs = []
    for d in load_kb().values():
        for f in d.faults.values():
            if not f.steps:
                continue
            title = f"{d.label}: {f.label}"
            body = [f"# {title}", ""]
            if f.symptoms:
                body.append(f"Symptoms: {', '.join(f.symptoms)}")
            if f.tools:
                body.append(f"Tools: {', '.join(f.tools)}")
            body += ["", "## Steps", ""] + [f"{i}. {s}" for i, s in enumerate(f.steps, 1)]
            docs.append((f"playbook-{d.key}-{f.key}.md", "\n".join(body) + "\n",
                         {"title": title, "source": "playbook", "device": d.label}))
    return docs


def manual_files(folder: Path) -> list[tuple[Path, dict]]:
    return [(p, {"title": re.sub(r"[_-]+", " ", p.stem).strip(), "source": "manual"})
            for p in sorted(folder.glob("*.pdf"))]


# ---- output ----------------------------------------------------------------------------

def write_local(out: Path, docs: list[Doc], manuals: list[tuple[Path, dict]]) -> list[tuple[str, bytes]]:
    """Write docs + sidecars to `out`; returns every (name, bytes) so the S3 upload can reuse them."""
    out.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, bytes]] = []
    for name, body, attrs in docs:
        files += [(name, body.encode("utf-8")), (f"{name}.metadata.json", sidecar(attrs).encode("utf-8"))]
    for path, attrs in manuals:
        files += [(path.name, path.read_bytes()), (f"{path.name}.metadata.json", sidecar(attrs).encode("utf-8"))]
    for name, data in files:
        (out / name).write_bytes(data)
    return files


def upload(files: list[tuple[str, bytes]], bucket: str, prefix: str) -> None:
    import boto3
    s3 = boto3.client("s3")
    for name, data in files:
        s3.put_object(Bucket=bucket, Key=f"{prefix}{name}", Body=data)
    print(f"uploaded {len(files)} objects to s3://{bucket}/{prefix}")


def sync(kb_id: str, ds_id: str, region: str | None) -> dict:
    """Start a Bedrock ingestion job and poll until it ends."""
    import boto3
    ba = boto3.client("bedrock-agent", region_name=region)
    job = ba.start_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=ds_id)["ingestionJob"]
    while job["status"] not in ("COMPLETE", "FAILED", "STOPPED"):
        time.sleep(5)
        job = ba.get_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=ds_id,
                                   ingestionJobId=job["ingestionJobId"])["ingestionJob"]
        print("ingestion:", job["status"])
    print("stats:", job.get("statistics"), job.get("failureReasons") or "")
    return job


def main(argv: list[str] | None = None) -> int:
    from app.config import get_settings
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ifixit", nargs="*", metavar="ITEM", help="iFixit search terms (no value = default list)")
    ap.add_argument("--per-item", type=int, default=8, help="guides per search term")
    ap.add_argument("--playbooks", action="store_true", help="export app/knowledge/repair_kb.yaml faults")
    ap.add_argument("--manuals", type=Path, help="folder of manufacturer PDFs")
    ap.add_argument("--bucket", default=os.getenv("S3_BUCKET") or s.s3_bucket)
    ap.add_argument("--prefix", default=s.kb_s3_prefix)
    ap.add_argument("--out", type=Path, help="local output folder (default: a temp folder)")
    ap.add_argument("--dry-run", action="store_true", help="write locally only, no S3 upload")
    ap.add_argument("--sync", action="store_true", help="start a Bedrock ingestion job and wait for it")
    ap.add_argument("--kb-id", default=s.kb_id)
    ap.add_argument("--data-source-id")
    ap.add_argument("--region", default=s.kb_region or s.bedrock_region_name)
    a = ap.parse_args(argv)

    docs: list[Doc] = []
    if a.ifixit is not None:
        docs += fetch_ifixit(a.ifixit or DEFAULT_ITEMS, a.per_item)
    if a.playbooks:
        docs += playbook_docs()
    manuals = manual_files(a.manuals) if a.manuals else []
    if not (docs or manuals or a.sync):
        ap.error("nothing to do: pass --ifixit, --playbooks, --manuals and/or --sync")
    if docs or manuals:
        out = a.out or Path(tempfile.mkdtemp(prefix="jugaad-kb-"))
        files = write_local(out, docs, manuals)
        print(f"{len(docs)} documents + {len(manuals)} PDFs written to {out}")
        if not a.dry_run:
            if not a.bucket:
                ap.error("--bucket (or S3_BUCKET) is required to upload")
            upload(files, a.bucket, a.prefix)
    if a.sync:
        if not (a.kb_id and a.data_source_id):
            ap.error("--sync needs --kb-id and --data-source-id")
        return 0 if sync(a.kb_id, a.data_source_id, a.region)["status"] == "COMPLETE" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
