# 🛠️ Jugaad Fixer

**A repair expert on WhatsApp that knows when to say STOP.**

Send a photo, a short video or a voice note of anything broken, in any Indian language. Jugaad Fixer tells you whether it's safe to fix at home, then walks you through the fix with an illustrated step-by-step guide, a guided chat or a live video call. It checks back in a few days later.

[**Live demo**](https://fixer.54.253.216.239.sslip.io) · Built for **AWS Winter Hacks 2026** · [MIT licence](LICENSE)

---

## The problem

When a mixer, fan, phone charger, mouse, chair or tap breaks, most people have three bad options:

- **Throw it away.** That means money spent and one more gadget in the landfill.
- **Call a technician.** That means waiting, paying for the visit, and hoping the price is fair.
- **Follow a random video.** It's often the wrong model, and it never asks whether the repair is safe.

So most people do nothing, even when the fix is a cheap part and ten minutes of work. What's missing isn't information. It's judgement: **is this safe for *me* to fix, and how?**

## How it works

1. **Type `jugaad`** to the bot's WhatsApp number. Until then it stays completely silent, so it can safely run on a personal number.
2. **Send a photo, video or voice note** in Hindi, Hinglish, Tamil, English or any other language.
3. It **asks one question at a time**, like a technician ("Does the LED light up?", "Send a photo of the battery contacts").
4. You get a **clear verdict with reasons:**

   | | Verdict |
   |---|---|
   | 🟢 | Fix it at home |
   | 🟡 | Fix it carefully, with every precaution spelled out |
   | 🔵 | Use your warranty, don't open it |
   | 🔴 | Needs an expert, and here's what to tell them |
   | ⛔ | **STOP**, unsafe right now |

5. **Fix it together:**
   - an illustrated PDF guide in your language, grounded in real repair manuals
   - step-by-step chat with tap-to-choose WhatsApp polls
   - a live video call where the AI watches your camera and talks you through it.
6. **Follow-ups on day 1, 3 and 7** ("Did the fix hold?"). If it's still broken, it tries the next likely cause or escalates. It remembers your past repairs next time.

Type `stop` to end a session. A session also ends after 15 minutes of silence, but the bot remembers where you left off.

## Why it's safe: the AI looks, the code decides

If you ask an AI model whether a repair is safe, you get confident answers that change every time and can't be audited. So the job is split in three:

| Layer | What it does |
|---|---|
| **Perception** (AI models) | Describes what it sees: the item, symptoms, hazards, and how deep the repair would go |
| **Triage engine** ([`triage.py`](backend/app/agent/triage.py)) | Deterministic, tested code turns those attributes into a verdict. It works for *any* object, because it scores generic risk (access depth, energy sources such as mains, lithium, gas or stored charge, skill, safety-critical parts), not specific products |
| **Safety policies** ([AWS Cedar](backend/app/policies/repair_safety.cedar)) | Readable policies that can only **veto** a home repair, never approve a riskier one. Sparks, a gas smell, a swollen battery or mains internals always escalate. They're public at `GET /api/policies` |

Guides can never go deeper than the verdict allows, and the conversation agent can't override it. Even if a model writes "totally safe", that text never reaches the user.

## Features

- **Strict wake word:** no reply, no blue ticks, no media download until someone types `jugaad`.
- **Photo, video and voice-note diagnosis** in Indian languages. Voice in gets voice out.
- **Conversation graph** (`gate → understand → diagnose / converse / guide / troubleshoot → triage → respond`):
  - natural chat at every stage
  - no repeated verdict cards
  - next-hypothesis troubleshooting when a fix doesn't work.
- **AWS Strands Agents** (optional) for free-text turns, with tools for reading the case, searching manuals and choosing an action. It falls back to the built-in graph on any failure.
- **Illustrated PDF guides:**
  - steps drawn from the user's own item
  - sources cited
  - free illustrations via Cloudflare Workers AI.
- **Grounded in real manuals:** built-in BM25 search over curated playbooks and iFixit guides, or Amazon Bedrock Knowledge Bases.
- **Live video call** (Gemini Live) with a camera watcher: after "bring it closer", the agent notices you did it and continues on its own.
- **Memory and follow-ups:** per-user repair history, day 1/3/7 check-ins, and live impact numbers (₹ saved, kg of e-waste avoided) on the website.
- **Built for free tiers:**
  - multi-provider AI ladders (Groq, Gemini, Gemma, Bedrock)
  - quota-aware cooldowns and circuit breakers
  - Redis sessions, plus a one-click self-test of every provider.

## Architecture

```mermaid
flowchart LR
  U((User)) -- "jugaad" + photo / video / voice --> WA[WhatsApp]
  WA <--> WAHA[WAHA gateway<br/>on Amazon EC2]
  WAHA -- webhook --> API[Jugaad Fixer API<br/>FastAPI on Amazon EC2]
  API --> G{{Conversation graph<br/>+ Strands Agents}}
  G --> AI[AI ladder<br/>Groq · Gemini · Gemma · Bedrock]
  G --> T{{Triage engine<br/>deterministic}}
  T --> C{{Cedar policies<br/>veto only}}
  G --> KB[Manual search<br/>BM25 / Bedrock KB]
  G --> PDF[Illustrated PDF<br/>Cloudflare AI · Nova Canvas]
  API --> DDB[(Amazon DynamoDB<br/>cases · memory · follow-ups)]
  API --> S3[(Amazon S3<br/>photos · PDFs)]
  API --> R[(Redis<br/>sessions · cache)]
  API -. day 1/3/7 .-> EB[EventBridge Scheduler<br/>+ Amazon SQS]
  U -- video link --> LIVE[Live call page]
  LIVE <--> API
  API <--> GL[Gemini Live]
```

### Tech stack

| | |
|---|---|
| **AWS services** | Amazon EC2, Amazon DynamoDB, Amazon S3. Integrated and switchable: Amazon Bedrock (Nova, Nova Canvas, Knowledge Bases), Amazon Transcribe, Amazon Polly, EventBridge Scheduler, Amazon SQS |
| **AWS open source** | [Strands Agents](https://github.com/strands-agents/sdk-python), [Cedar](https://www.cedarpolicy.com/) (`cedarpy`), boto3 |
| **AI (free tiers)** | Groq (text, vision, Whisper), Google Gemini / Gemma, Gemini Live, Cloudflare Workers AI, Pollinations |
| **Backend** | Python 3.12, FastAPI, Redis, WeasyPrint (PDF), ffmpeg |
| **WhatsApp** | WAHA (GOWS engine): messages, media, voice notes, polls |
| **Dev** | pytest (~400 tests), LocalStack, Docker |

Our AWS account is on the Free plan, which blocks Bedrock, so the AI currently runs on free-tier providers. Switching to Bedrock is one setting (`BEDROCK_ENABLED=true`).

## Quick start (local)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example .env                                # add GROQ_API_KEY and GEMINI_API_KEY, set BEDROCK_ENABLED=false
pytest                                                 # no API keys needed
uvicorn app.main:app --reload
```

- Chat without WhatsApp: open `http://localhost:8000/docs`, call `POST /dev/chat` (start with `jugaad`), then `GET /dev/guide?chat_id=dev:local` for the PDF.
- Local AWS (DynamoDB, S3, SQS) plus Redis: `docker compose -f docker-compose.localstack.yml up --build`, then `pytest -m localstack`.
- The live call needs HTTPS on a phone, for example `cloudflared tunnel --url http://localhost:8000`.

## Deploy

See **[docs/deployment.md](docs/deployment.md)** for the free-plan setup, WhatsApp (WAHA), AWS and IAM, Redis, illustrations, follow-ups, repair manuals and going paid with Bedrock. Every setting is documented in [`.env.example`](.env.example).

After deploying, two endpoints tell you what's working:
- `GET /api/diag/ai?secret=<WEBHOOK_SECRET>`: a live test of every AI provider.
- `GET /api/diag?secret=<WEBHOOK_SECRET>`: storage, WhatsApp session, breakers and recent errors.

## Project layout

```
backend/app/
  main.py · runtime.py · config.py      FastAPI app, wiring, settings
  channels/  waha.py · site.py          WhatsApp webhook, polls, media, voice · website API
  agent/     graph.py · brain.py        conversation graph and state
             triage.py · policy.py      deterministic safety engine · Cedar veto layer
             strands_agent.py           Strands Agents conversation node (optional)
             memory.py · followups.py · impact.py · choices.py · prompts.py
  policies/  repair_safety.cedar        safety policies + schema
  ai/        llm.py (provider ladders) · groq · gemini · bedrock · images · voice · media
  guide/     planner · illustrate · pdf illustrated PDF repair guides
  knowledge/ repair_kb.yaml · rag.py    curated playbooks · manual search
  live/      session.py · watcher.py    Gemini Live call + camera watcher
  sessions.py · store.py                Redis sessions/cache · DynamoDB + S3
  web/ · live/static/                   landing page · call page
backend/scripts/                        ingest_kb.py (repair manuals), compare_models.py
backend/tests/                          ~400 tests (triage, policies, conversation, WhatsApp, AI ladders, …)
docs/deployment.md                      production setup
```

## Team

- **Shriram Dixit**: architecture, safety engine and Cedar policies, WhatsApp assistant, AWS integration, reliability.
- **Kshitij Shinde**: live video call, camera watcher, website and call UI.

## Licence

The code is released under the [MIT License](LICENSE). Repair guides fetched from iFixit with `scripts/ingest_kb.py` are licensed **CC BY-NC-SA 3.0** by their authors. The PDFs credit each source, and that content may not be used commercially.

Jugaad Fixer gives general guidance, not professional advice. When in doubt, and whenever it says STOP, call a qualified technician.
