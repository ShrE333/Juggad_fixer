# Built-in manual corpus

Markdown repair guides in this folder (plus an optional `<name>.md.metadata.json` sidecar with
`{"metadataAttributes": {"title": ..., "source_url": ..., "source": ..., "license": ...}}`) are indexed at startup
by the built-in BM25 search (`app/knowledge/rag.py`), so the bot can ground its PDF guides in real manuals without
Amazon Bedrock Knowledge Bases. This folder ships inside the Docker image (the Dockerfile copies `app/`).

Fill it for free:

    python scripts/ingest_kb.py --playbooks --ifixit --local

then commit the generated files and redeploy. This README is never indexed.

## Attribution

Guides downloaded from iFixit (https://www.ifixit.com) are licensed CC BY-NC-SA 3.0
(https://creativecommons.org/licenses/by-nc-sa/3.0/): attribution, non-commercial, share-alike. Each document keeps
its source URL and licence, and the PDF guide cites them in its "Sources" section. Keep that attribution if you
redistribute the corpus, and do not use iFixit content commercially.
