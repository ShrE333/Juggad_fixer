# 🛠️ Jugaad Fixer

**An AI repair expert that lives inside your own WhatsApp, for anything broken.** It decides what you can safely fix at home and what has to go to an expert. Then it guides the repair over chat, voice notes, or a live video call.

**No bot number.** You open the website and scan a QR code (or enter a pairing code). Jugaad Fixer joins your WhatsApp as a linked device and lives only in your **"Message yourself"** chat. Type **jugaad** there to wake it up, and **bye** to make it go quiet. It never reads any other chat.

Built for the Amazon **Winter Hacks** problem statement.

> Send a photo of a broken mixer, phone, fan, chair, bicycle or tap → the agent asks the 1–3 questions a technician would ask → it gives a **clear, explainable verdict** → it walks you through the fix step by step (or tells you exactly what to say to the technician, with warranty info found in the background).

---

## The core idea: the LLM looks, the code decides

The hard part of this problem is classifying a repair as *home-fixable* or *expert-only*. If you ask an LLM that directly, you get confident answers that change from run to run and can't be audited. One bad answer ("sure, open the microwave") can hurt someone.

So Jugaad Fixer splits the job in two:

| Layer | Who | Job |
|---|---|---|
| **Perception** | Gemini (vision) / Groq (text) | Identify the object, read labels, find symptoms and hazards, and estimate the repair's **risk attributes** |
| **Decision** | `agent/triage.py`, plain deterministic code | Turn those attributes into a verdict using safety rules that can't be argued with |

The decision works for **any object** because it never reasons about specific products. It scores the repair on generic dimensions:

- **Access depth**: `external → user_serviceable → open_casing → internal_live → sealed_system`
- **Energy sources**: mains, stored charge (capacitors), high voltage, lithium, gas/fuel, refrigerant, pressure, spring tension, heat, blades, chemicals. Each one becomes dangerous at a certain depth.
- **Skill & special tools**: soldering, welding or gauges push the job up a level.
- **Safety-critical**: would a bad repair injure someone (chair, ladder, brakes, helmet)?
- **Live hazards**: smoke, sparks, shock, gas smell → **STOP**. Swollen battery, burnt PCB, liquid inside → **EXPERT**.
- **Warranty**: any job that involves opening the item goes to the brand when it's under warranty.

Output: 🟢 DIY · 🟡 DIY-carefully · 🔵 Warranty · 🔴 Expert · ⛔ Stop. Each verdict comes with a risk score, reasons, safety notes, an Amazon part link (for DIY) or a nearby repair-shop link (for expert jobs).

**Curated playbooks** (`knowledge/repair_kb.yaml`) are an optional fast path. They currently cover 22 common items and 64 faults (appliances, gadgets, a chair, a bicycle, a tap, a zip). For those faults they pin the depth and supply **safety-reviewed steps**, so the LLM doesn't invent the procedure. Anything else is handled by the generic engine.

Why this wins: **explainable** (every verdict lists its reasons), **testable** (`tests/test_triage.py`), **consistent** (WhatsApp and video use the same engine), and **safe by construction**.

---

## Architecture

```mermaid
flowchart LR
  U((User)) -- "jugaad" + photo / voice in own chat --> WA[WhatsApp<br/>Message yourself]
  WA <--> WAHA[WAHA · GOWS<br/>Easypanel on EC2]
  WAHA -- webhook --> API[Jugaad Fixer API<br/>FastAPI on EC2]
  API -- voice note --> SV[Sarvam STT/TTS]
  API -- photos --> GV[Gemini Flash · vision]
  API -- text turns --> GQ[Groq · fastest LLM]
  API --> TR{{Triage engine<br/>deterministic}}
  API --> DB[(DynamoDB · cases)]
  API --> S3[(S3 · photos)]
  API -. background .-> WR[Warranty lookup<br/>Gemini Search / Groq compound]
  U -- scans QR on website --> SITE[Website<br/>link WhatsApp]
  SITE -- create session + webhook --> WAHA
  U -- types video / taps link --> WEB[Live call page<br/>camera + mic]
  WEB <-- WebSocket PCM + 1fps frames --> API
  API <-- Live API --> GL[Gemini Live<br/>native audio + video]
  GL -- tool: assess_repair --> TR
```

### Low-latency choices
- **The webhook is acknowledged immediately.** Work runs in the background, and the user sees ✓✓ blue ticks plus "typing…" within about 1 second.
- **Model routing**: text-only turns go to **Groq** (the fastest option), and photo turns go to **Gemini Flash**. Either one falls back to the other.
- **Curated steps for known faults** cost no LLM call (English).
- **Warranty lookup runs in parallel** as soon as a brand is read from a label. It doesn't block the conversation and arrives as a follow-up message.
- **Live call**: Gemini Live native-audio model (speech-to-speech, no separate STT→LLM→TTS chain), 40 ms mic chunks, 1 fps video, instant cut-off when the user interrupts.
- **Region `ap-south-1` (Mumbai)**, close to Indian users.

---

## How users get it: the bot lives in your own chat

1. Open the website → **Connect WhatsApp** → scan the QR (WhatsApp → Settings → Linked devices → Link a device). On the same phone, use **Link with phone number** and type the 8-character code instead.
2. The backend creates **one WAHA session per user** (`jf_xxxx`, free multi-session since WAHA 2026.6.1) with our webhook already configured, and posts a welcome message into the user's **Message yourself** chat.
3. The user types **jugaad** in that chat → the bot wakes. **bye** or 2 hours of silence → it sleeps again (that chat is also the user's notes).

**Privacy and loop safety** ([waha.py](backend/app/channels/waha.py)):
- We subscribe to `message.any` (it includes the user's own messages). Everything that isn't the user typing in their own chat is dropped at the webhook, before any download, storage or logging. WAHA's `ignore` config also mutes groups, status, channels and broadcasts.
- The bot's replies also show up as "from me" in that chat. They're dropped by `source == "api"`, by an invisible marker on every bot message, and by remembering the ids we sent. Without this the bot would talk to itself.
- While the bot is asleep, media in the chat isn't even downloaded.

## Video calls

WhatsApp can't host the video call: WAHA can't carry call media, and the official Calling API is voice-only (Meta lists video as *"planned"*). And since the bot lives in your own chat, there's no number to call anyway. So the video call is a **web page**:
- type **video** in the chat → you get a private link tied to your case, and a **call summary is posted back to your chat** afterwards;
- or press **Start a video call** on the website once connected;
- or **Try a video call** (`/call`) with no WhatsApp at all, which is good for judges and demos.

The AI (Gemini Live) sees the camera at 1 fps, hears and speaks in your language, and must call `assess_repair` (the same triage engine) before giving a verdict.

## Conversation flow (WhatsApp)

0. 💬 The user types **jugaad** in their *Message yourself* chat (a 👀 reaction confirms it's working).
1. 📸 The user sends a photo and/or text/voice note (any Indian language, via Sarvam).
2. 🔍 **Diagnose**: the agent asks *one* high-value question at a time (or asks for a specific photo, e.g. the label) until its confidence is ≥ 0.75 or it has asked 4 questions. Danger signs skip straight to a verdict.
3. ⚖️ **Verdict card** from the triage engine, translated into the user's language.
4. 🛠️ **start** → guided repair, one step at a time. If the user sends a photo mid-repair, the agent checks it. If a new hazard appears (e.g. a swollen battery), the agent **re-triages and stops the repair**.
5. 📹 **video** at any time → live call. 🔄 **new** → new problem. 👋 **bye** → bot sleeps.

Voice notes get both a text and a voice reply (Sarvam Bulbul).

---

## Project layout

```
backend/
  app/
    main.py               FastAPI app (+ /dev/chat for testing without WhatsApp)
    runtime.py            singletons
    config.py             env settings
    store.py              DynamoDB + S3 (AWS) or in-memory
    channels/waha.py      self-chat webhook (privacy + loop guards), media, voice notes, WAHA sessions
    channels/connect.py   website API: create session, QR / pairing code, status, video link, unlink
    web/index.html        landing page: connect WhatsApp, start video call
    agent/
      triage.py           ⭐ the decision engine
      brain.py            diagnose → verdict → guide state machine
      prompts.py          perception prompts (LLM never decides)
      case.py             per-user case state
      warranty.py         background warranty/service lookup
    ai/                   gemini.py · groq.py · sarvam.py · llm.py (routing)
    knowledge/            repair_kb.yaml playbooks + loader
    live/session.py       Gemini Live bridge + tools (assess_repair, record_item_info, ...)
    live/static/live.html mobile video-call page
  tests/                  triage + conversation-flow tests
```

---

## Run locally

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate      # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
cp ../.env.example .env                             # fill GEMINI_API_KEY, GROQ_API_KEY, SARVAM_API_KEY
pytest                                              # triage + flow tests (no API keys needed)
uvicorn app.main:app --reload
```

Talk to the agent without WhatsApp at `http://localhost:8000/docs` → `POST /dev/chat`.
Locally, WhatsApp linking won't work: `WAHA_URL=http://waha:3000` only resolves inside the Easypanel project. The site then says *"WhatsApp service is unreachable"* (that's expected). Point `WAHA_URL` at a WAHA you can reach to test linking locally.
For the live page on a phone you need HTTPS. Use your Easypanel domain or `cloudflared tunnel --url http://localhost:8000`.

## Deploy on AWS (Easypanel on EC2)

1. **EC2** (`ap-south-1`, t3.small or bigger) already runs Easypanel + WAHA.
2. In the same Easypanel project, create an **App** from this repo, build path `backend/` (Dockerfile). Add a domain (Easypanel gives HTTPS) and paste the env vars from `.env.example`. Set `WAHA_URL=http://<waha-service-name>:3000`.
3. **DynamoDB**: create table `jugaad_fixer` with partition key `pk` (String) and TTL attribute `ttl`. **S3**: create a bucket for photos. Attach an **IAM role** to the EC2 instance with access to both, then set `DYNAMODB_TABLE` and `S3_BUCKET`.
4. Make sure WAHA is **2026.6.1 or newer** (free multi-session) and that it can reach `PUBLIC_BASE_URL`. No manual webhook setup is needed: each user's session is created with the webhook.
5. Open `https://<your-domain>/` → Connect WhatsApp → scan → type **jugaad** in *Message yourself*.

## Troubleshooting

- **`GET /api/diag?secret=<WEBHOOK_SECRET>`**: one JSON view of everything the app depends on: which API keys are set, which Gemini models are *actually* in use, WAHA version, and every WAHA session with its status and whether our webhook is attached.
- **Sessions linked from the WAHA dashboard** are picked up automatically: every 60 s the backend attaches its webhook to any WAHA session that lacks it, keeping that session's other webhooks. To do it right away: `POST /api/admin/sync?secret=<WEBHOOK_SECRET>`.
- **Gemini model names**: if `GEMINI_MODEL` / `GEMINI_LIVE_MODEL` isn't available for your key, the backend picks the best available model and logs a warning (it used to fail silently, so the video call hung up straight away).
- **Video call ends instantly**: the call page now shows the real reason (missing key, model, quota).
- **Phone says "couldn't link device"**: update the WAHA image (`devlikeapro/waha:gows` or `latest`). WhatsApp rejects outdated linked-device clients.

## Roadmap
- [ ] Repair history and "fixed it!" outcomes in DynamoDB → learn which verdicts were right
- [ ] Amazon product API for real part prices/availability instead of search links
- [ ] Book a technician (Amazon Home Services / local partners) straight from an expert verdict
- [ ] Clean up sessions that never finished linking; per-user usage limits
- [ ] Bedrock/Claude as an optional perception model; CloudWatch dashboards for latency per stage
