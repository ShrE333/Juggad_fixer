# 🛠️ Jugaad Fixer

**An AI repair expert on WhatsApp, for anything broken.** Message the Jugaad Fixer number with a photo or a voice note (any Indian language). It decides what you can safely fix at home and what needs an expert, then guides you with an **illustrated step-by-step PDF**, guided chat repair, or a live video call.

Built for the AWS **Winter Hacks** challenge. Storage and scheduling run on AWS (S3, DynamoDB, EventBridge Scheduler, SQS, EC2); AI and voice run on AWS (Bedrock, Transcribe, Polly) **when Bedrock is enabled**, or entirely on free tiers (Groq, Gemini/Gemma, Pollinations) otherwise, see [Running on free plans](#running-on-free-plans). The live video call uses Gemini Live.

> Photo of a broken mixer, phone, fan, chair, bicycle or tap → 1 to 3 questions a technician would ask → **clear, explainable verdict** → illustrated PDF guide and guided repair (or what to tell the technician, with warranty info found in the background).

**Business-number mode:** the owner links ONE WhatsApp number to WAHA. Anyone who messages that number talks to the bot, one private conversation per sender. Groups, channels and status are ignored.

---

## Running on free plans

Everything works without paid AI. On the AWS **Free plan** Bedrock answers "Operation not allowed" (so Nova, Nova Canvas and Knowledge Bases are unavailable), and Gemini/Groq are on their free tiers. Set `BEDROCK_ENABLED=false` and the bot runs on this stack:

| Job | Free provider |
|---|---|
| Text, photo diagnosis, voice-note transcription (Whisper) | **Groq** (`GROQ_API_KEY`) |
| Video diagnosis, vision fallback, camera watcher | **Gemini / Gemma** on one free `GEMINI_API_KEY` (Gemma has its own larger quota) |
| Live video call | **Gemini Live** (same key) |
| Step illustrations in the PDF | **Cloudflare Workers AI** (free account, one picture per step) or **Pollinations** (keyless; receives only the text prompt, never your photo or personal data). Without an image the PDF shows a numbered panel for that step |
| Repair manuals for grounded guides | **Built-in search** (BM25 over our playbooks + `app/knowledge/corpus/`), no Bedrock Knowledge Base |
| Storage, follow-ups | AWS free tier: **DynamoDB, S3, EventBridge Scheduler, SQS** |
| Voice transcription / voice replies | **Transcribe / Polly** if your plan allows them (check `GET /api/diag/ai?secret=...`), else Groq Whisper (STT) and Sarvam (TTS) via the ladders |

Copy-paste for `.env` / Easypanel (`GROQ_SEARCH_MODEL` is empty because `groq/compound` returns 404 on free keys):

```env
BEDROCK_ENABLED=false
# default ladders (leave as is, or set explicitly):
TEXT_LADDER=groq,gemini-lite,gemma,gemini,bedrock
VISION_LADDER=groq-vision,gemma,gemini-lite,gemini,bedrock
VIDEO_LADDER=gemini-lite,gemini,bedrock
WATCH_LADDER=gemma,groq-vision,gemini-lite,gemini,bedrock
STT_LADDER=aws,groq,sarvam
TTS_LADDER=aws,sarvam
IMAGE_LADDER=bedrock,gemini-image,cloudflare,pollinations
CF_ACCOUNT_ID=<optional: free Cloudflare account id>
CF_API_TOKEN=<optional: Workers AI token>
USE_POLLS=true
GROQ_API_KEY=<your free Groq key>
GEMINI_API_KEY=<your free Google AI Studio key>
GROQ_SEARCH_MODEL=
KB_ID=
```

**Bake iFixit guides into the image (free manual search).** The built-in index reads every `*.md` in `backend/app/knowledge/corpus/` (and `KB_LOCAL_DIR`) at startup:

```bash
cd backend
python scripts/ingest_kb.py --playbooks --ifixit --local     # downloads iFixit guides into app/knowledge/corpus/
git add app/knowledge/corpus && git commit -m "Add repair manual corpus"   # then redeploy
```

iFixit content is CC BY-NC-SA 3.0 (attribution, non-commercial); the PDF cites each source. See `app/knowledge/corpus/README.md`.

**Free-tier limits and how the bot degrades.** Each provider has per-minute and per-day quotas. When one is exhausted the ladder moves on to the next, and that provider/model rests on a cooldown (a minute or more, longer for daily quota) instead of slowing every message. Pollinations also cools down for 60 s after a 429/5xx/timeout. If every provider is rate-limited the user gets a polite "I'm overloaded, try again in a few minutes" message rather than an error, and a guide without images still ships (numbered panels). Expect the slowest part to be Pollinations (the guide has a ~75 s image budget, 2 images at a time).

**Polls, better pictures, new vision model.**

- **Tap-to-choose menus (`USE_POLLS=true`, default).** Menus ("What next?", yes/no, ...) are sent as native WhatsApp polls (WAHA `sendPoll`); a tap arrives as a `poll.vote` webhook event (the bot subscribes to it automatically within a minute of starting) and is handled exactly like typing that option. Set `USE_POLLS=false` for numbered text options; they are also the automatic fallback when `sendPoll` fails.
- **Cloudflare Workers AI images (free).** Create a free Cloudflare account, open My Profile -> API Tokens -> Create Token -> the "Workers AI" template, and copy the token. The account id is in the dashboard URL (`dash.cloudflare.com/<ACCOUNT_ID>/...`). Set `CF_ACCOUNT_ID` and `CF_API_TOKEN` (model: `CF_IMAGE_MODEL`, default FLUX schnell). Every step then gets its own picture within the free daily allowance (an exhausted allowance rests for an hour). Only the text prompt is sent, never your photo.
- **Nano Banana (`GEMINI_IMAGE_MODEL`).** Edits the user's real photo into each step, so the pictures show *their* item. The Gemini API has no free tier for image models, so this needs a paid Gemini key; leave it empty on free plans.
- **`IMAGE_LADDER=bedrock,gemini-image,cloudflare,pollinations`** is the default; unconfigured providers are skipped. With no Cloudflare keys only the cover is illustrated (keyless Pollinations allows one image per ~45 s) and the other steps get numbered panels.
- **`GROQ_VISION_MODEL=qwen/qwen3.8-27b`** is the new default for photo diagnosis, because Llama 4 Scout was retired.

**Going paid later:** set `BEDROCK_ENABLED=true`, keep (or reorder) the ladders so `bedrock` comes first where you want it, and optionally set `KB_ID`. Nothing else changes.

---

## The core idea: the LLM looks, the code decides

If you ask an LLM directly whether a repair is safe, you get confident answers that change run to run and can't be audited. So the job is split:

| Layer | Who | Job |
|---|---|---|
| **Perception** | Groq / Gemini free tiers, or Amazon Bedrock when enabled (Nova Pro for photos, Nova Lite for text) | Identify the object, read labels, find symptoms and hazards, estimate the repair's **risk attributes** |
| **Decision** | `agent/triage.py`, deterministic code | Turn those attributes into a verdict with safety rules that can't be argued with |
| **Illustration** | Pollinations (free) or Nova Canvas when Bedrock is enabled, + `guide/` | Render the verdict and steps into an illustrated PDF |

The decision works for **any object** because it scores generic dimensions, never specific products:

- **Access depth**: `external → user_serviceable → open_casing → internal_live → sealed_system`
- **Energy sources**: mains, stored charge, high voltage, lithium, gas, refrigerant, pressure, springs, heat, blades, chemicals
- **Skill and special tools**, **safety-critical** items (chair, ladder, brakes, helmet)
- **Live hazards**: smoke, sparks, shock, gas smell → **STOP**. Swollen battery, burnt PCB, liquid inside → **EXPERT**
- **Warranty**: opening an item under warranty goes to the brand

Output: 🟢 DIY · 🟡 DIY-carefully · 🔵 Warranty · 🔴 Expert · ⛔ Stop, with a risk score, reasons, safety notes, an Amazon part link (DIY) or a repair-shop link (expert). Curated playbooks (`knowledge/repair_kb.yaml`, 22 items, 64 faults) supply safety-reviewed steps for common faults; everything else uses the generic engine.

---

## Grounded in real repair manuals (built-in search, or Bedrock Knowledge Bases when enabled)

"What if the AI invents a dangerous step?" The guide's steps are grounded in real manuals:

1. **Triage decides** (deterministic code): DIY or not, and how deep the repair may go.
2. **Retrieval:** for a DIY verdict the planner searches repair manuals (`app/knowledge/rag.py`): by default a **built-in BM25 index** over our curated playbooks plus any Markdown in `app/knowledge/corpus/` (iFixit guides baked in with `--local`); when Bedrock is enabled and `KB_ID` is set, an **Amazon Bedrock Knowledge Base** instead (falling back to the built-in index if it errors).
3. **Plan constrained by the verdict:** the LLM prefers matching manual steps but may never go deeper than the verdict's access depth (manual steps that open casings or touch mains/batteries become "call an expert if" notes), and never contradicts the curated playbook or safety notes.
4. **Cited sources:** the PDF ends with a **Sources** section (title, URL, licence) listing only the passages the plan really used.

No matching manual, a slow Bedrock KB (6 s budget) or any error just means the guide is planned without those passages, exactly as before.

iFixit guides are **CC BY-NC-SA 3.0**: non-commercial use with attribution. The PDF shows the attribution and licence; keep it that way and don't use this corpus commercially.

### Knowledge Base setup (only when Bedrock is enabled)
1. Fill the corpus (needs AWS creds and `S3_BUCKET`; from a laptop with admin creds is fine):
   `cd backend && python scripts/ingest_kb.py --playbooks --ifixit` (default list of ~25 household items, `--per-item 8`; or name items: `--ifixit keyboard "mixer grinder"`). Add manufacturer PDFs with `--manuals ./pdfs`. Use `--out DIR --dry-run` to only write the documents locally.
2. **Bedrock console → Knowledge bases → Create knowledge base with vector store.**
   - Data source: **Amazon S3**, bucket = `S3_BUCKET`, prefix `kb/` (the script's `KB_S3_PREFIX`). Metadata sidecars (`*.metadata.json`) are picked up automatically.
   - Embeddings model: **Amazon Titan Text Embeddings V2**.
   - Vector store: **Amazon S3 Vectors** (cheapest; avoid OpenSearch Serverless, which bills around the clock). Pick a region where Knowledge Bases and S3 Vectors are both available and set `KB_REGION` to it if it differs from `BEDROCK_REGION`/`AWS_REGION`.
3. Sync: `python scripts/ingest_kb.py --playbooks --sync --kb-id <KB_ID> --data-source-id <DS_ID>` (re-run `--sync` alone after adding documents). It waits for the ingestion job and prints stats.
4. Set `KB_ID=<KB_ID>` (and `KB_REGION`) on the API. Optional tuning: `KB_RESULTS`, `KB_MIN_SCORE`.

## Follow-ups & memory

A repair doesn't end at the verdict, so the bot checks back in.

- **Lifecycle:** after every verdict it schedules check-ins on **day 1, 3 and 7** (`FOLLOWUP_DAYS`). Each is a short WhatsApp message with numbered replies: **1** fixed · **2** still broken · **3** need help. Day 7 ends with "if anything else breaks, just type *jugaad*". Replying 1 closes the case and counts toward the impact numbers.
- **Opt-out:** reply *stop* at any time and no more follow-ups are sent. `FOLLOWUPS_ENABLED=false` turns the feature off globally.
- **Time window:** messages go out only between 9:00 and 21:00 in `TIMEZONE` (default `Asia/Kolkata`; `FOLLOWUP_WINDOW=9-21`). One that falls outside the window waits for the next opening.
- **Privacy:** we only ever message people who messaged us first, never groups, and never cold. A profile holds just their past repairs (item, fault, verdict, outcome) in DynamoDB, used to say "Welcome back! Last time we fixed your table fan" and to let the diagnosis ask "is this the same mixer?".
- **Anytime:** typing *jugaad* opens a conversation.
- **Scheduling:** with `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN` and `FOLLOWUP_SCHEDULER_ROLE_ARN` set, each check-in is a one-time **EventBridge Scheduler** `at()` schedule that sends a message to an **SQS** queue and deletes itself; the API long-polls the queue. Without them an in-app scheduler runs instead; its pending follow-ups are saved in the store, so they survive restarts when DynamoDB is configured (with in-memory storage they're lost on restart).

### EventBridge Scheduler + SQS setup
1. **SQS:** create a standard queue named `jugaad-followups` (same region as the API). Note its URL and ARN.
2. **Scheduler role:** create an IAM role with trust policy for `scheduler.amazonaws.com`, and a permission policy allowing `sqs:SendMessage` on the queue. Note its ARN.

Trust policy:
```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": { "Service": "scheduler.amazonaws.com" },
    "Action": "sts:AssumeRole"
  }]
}
```
Permission policy (replace `REGION`, `ACCOUNT`):
```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "sqs:SendMessage",
    "Resource": "arn:aws:sqs:REGION:ACCOUNT:jugaad-followups"
  }]
}
```
3. **EC2 instance role:** add this statement set (replace `REGION`, `ACCOUNT`, `SCHEDULER_ROLE_NAME`):
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "FollowupSchedules",
      "Effect": "Allow",
      "Action": ["scheduler:CreateSchedule", "scheduler:DeleteSchedule"],
      "Resource": "arn:aws:scheduler:REGION:ACCOUNT:schedule/default/jf-*"
    },
    {
      "Sid": "PassSchedulerRole",
      "Effect": "Allow",
      "Action": "iam:PassRole",
      "Resource": "arn:aws:iam::ACCOUNT:role/SCHEDULER_ROLE_NAME",
      "Condition": { "StringEquals": { "iam:PassedToService": "scheduler.amazonaws.com" } }
    },
    {
      "Sid": "FollowupQueue",
      "Effect": "Allow",
      "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"],
      "Resource": "arn:aws:sqs:REGION:ACCOUNT:jugaad-followups"
    }
  ]
}
```
4. **Env vars:** `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN`, `FOLLOWUP_SCHEDULER_ROLE_ARN`. After a verdict, a schedule should appear in the EventBridge Scheduler console.

## Impact tracking

`GET /api/impact` is public (aggregates only, no personal data) and feeds the live section on the website.

| Number | Meaning |
|---|---|
| Repairs guided | Cases that reached a verdict |
| Fixed / fix success rate | Users who replied "fixed" to a follow-up, and that share of repairs |
| ₹ saved | **Estimate.** For each fixed DIY repair: `TECHNICIAN_VISIT_INR` (default 500) minus the part cost. Not measured savings |
| kg e-waste avoided | **Estimate.** Typical weight of an item of that kind, counted when it was repaired instead of thrown away |
| Verdicts by tier | DIY, careful, warranty, expert, stop |
| Dangerous situations stopped | Cases where triage returned ⛔ Stop |

Fixed counts rely on users telling us; people who never reply aren't counted, so the real numbers are likely higher, and the rupee and kg figures are rough by design.

## Videos and LLM choice

- The bot understands **WhatsApp videos** (Amazon Nova video understanding). Settings: `BEDROCK_VIDEO_MODEL` (empty = `BEDROCK_MODEL`) and `VIDEO_MAX_SECONDS` (longer clips are trimmed).
- `LLM_PRIMARY=bedrock|gemini` picks the first LLM. Gemini Flash is stronger at photo perception; Bedrock keeps everything on AWS. The other one is always the automatic fallback.

---

## Architecture

```mermaid
flowchart LR
  U((Anyone)) -- photo / voice / text --> WA[WhatsApp<br/>Jugaad Fixer number]
  WA <--> WAHA[WAHA · GOWS<br/>Easypanel on EC2]
  WAHA -- webhook: message --> API[Jugaad Fixer API<br/>FastAPI on EC2]
  API -- voice note --> TR1[Amazon Transcribe]
  API -- reply in voice --> PO[Amazon Polly]
  API -- photo + text turns --> BR[Amazon Bedrock<br/>Nova Pro / Lite]
  API --> TG{{Triage engine<br/>deterministic}}
  TG --> CD{{Cedar safety policies<br/>veto only}}
  API -. STRANDS_ENABLED .-> SA[Strands agent<br/>Groq + tools]
  SA -- chooses action --> TG
  LS[LocalStack<br/>dev only] -. emulates .- DB
  API -- step images --> NC[Nova Canvas]
  API --> PDF[Illustrated PDF guide]
  PDF -- sendFile --> WAHA
  API --> DB[(DynamoDB · cases, user memory)]
  API --> S3[(S3 · photos, PDFs)]
  API -. background .-> WR[Warranty lookup]
  API -- verdict: schedule day 1/3/7 --> EB[EventBridge Scheduler]
  EB -- at() message --> SQS[(Amazon SQS<br/>jugaad-followups)]
  SQS -- long poll --> API
  API -- check-in message --> WAHA
  SITE[Website<br/>wa.me link + QR + live impact] --> WA
  SITE -- GET /api/impact --> API
  U -- taps video link --> WEB[Live call page<br/>camera + mic]
  WEB <-- WebSocket PCM + 1fps frames --> API
  API <-- Live API --> GL[Gemini Live<br/>native audio + video]
  GL -- tool: assess_repair --> TG
```

| Concern | Service |
|---|---|
| Photo understanding, reasoning, translation | Amazon Bedrock (Nova Pro / Nova Lite, Converse API) |
| Guide illustrations | Amazon Nova Canvas (us-east-1) |
| Voice note to text | Amazon Transcribe (S3 in, job, delete) |
| Text to voice note | Amazon Polly (neural, Hindi and Indian English) |
| Cases, chat state, per-user repair memory, impact counters | DynamoDB |
| Follow-up scheduling (day 1, 3, 7) | Amazon EventBridge Scheduler (one-time `at()` schedules) |
| Follow-up delivery queue | Amazon SQS (`jugaad-followups`) |
| Photos, PDF guides | S3 (presigned links) |
| Hosting | EC2 ap-south-1 (Easypanel: API + WAHA) |
| Live video call | Gemini Live (needs `GEMINI_API_KEY`) |
| Safety policies | AWS Cedar (`repair_safety.cedar`, veto-only) |
| Conversation agent (optional) | AWS Strands Agents on Groq |
| Local AWS emulation (dev) | LocalStack (DynamoDB, S3, SQS) |
| Optional fallbacks | Sarvam (voice), Groq / Gemini (LLM) |

### Low-latency choices
- The webhook is acknowledged immediately; work runs in the background. Users see blue ticks and "typing…" within about a second.
- Fast model for text-only turns, Nova Pro only when there is a photo. Curated steps cost no LLM call.
- Warranty lookup runs in parallel and arrives as a follow-up message.
- Live call: speech-to-speech native audio, 40 ms mic chunks, 1 fps video, instant interruption.

## Conversation flow

**Strict sessions (the bot runs on a personal number):** nobody gets *any* response - no reply, no blue ticks, no typing - until they type **jugaad** (or "jugaad my fan is not working"). **stop** / bye / bas / band karo ends the session; 15 minutes of silence ends it too, with one short note. Sessions end, memory doesn't: "jugaad" within 3 days resumes the unfinished repair, and past repairs stay in the user's profile. Photos, videos and voice notes never wake the bot (a stranger's media is never downloaded). The only exception is a 1/2/3 reply to a day-1/3/7 follow-up. Settings: `SESSION_TIMEOUT_MINUTES`, `SESSION_END_NOTICE`, `CASE_RESUME_HOURS`.

1. 📸 The user sends a photo and/or a voice note or text (any language). Voice in, voice out (first short reply).
2. 🔍 **Diagnose**: one high-value question at a time until confidence is at least 0.75 or 4 questions were asked. Danger signs skip to a verdict.
3. ⚖️ **Verdict card** from the triage engine, in the user's language.
4. 📄 **Illustrated PDF guide**: steps with Nova Canvas pictures, sent to the chat as a document (`sendFile`). A stored copy is kept in S3.
5. 🛠️ **start** → guided repair, one step at a time; photos mid-repair are checked, new hazards re-triage and stop the repair.
6. 📹 **video** → live call link (a web page, because WhatsApp can't carry call media through WAHA). The summary is posted back to the chat. **new** starts a new problem.

Inside a session, a sticker, document or location gets a short hint to send a photo, video or voice note.

### Redis (optional, recommended)
`REDIS_URL` holds live sessions (`jf:sess:*`, auto-expiring), webhook de-dup (`jf:seen:*`), the flood guard (`jf:flood:*`) and a 30-day translation cache (`jf:l10n:*`) that saves free-tier AI quota. On Easypanel: add a **Redis** service in the same project and set `REDIS_URL=redis://default:<password>@<redis-service-name>:6379`. Without it (or if Redis is down) the app uses in-memory state; sessions then reset on restart, but cases and memory live in DynamoDB either way. `/api/diag` shows `redis.connected` and `active_sessions`.

## Local development with LocalStack

Run the API against emulated DynamoDB, S3 and SQS, with no AWS account:

```bash
cp .env.example backend/.env
docker compose -f docker-compose.localstack.yml up --build
```

This starts `localstack` (port 4566), `redis` and `fixer` (http://localhost:8000). On startup `localstack/init/ready.d/10-jugaad.sh` (idempotent; keep LF line endings and `chmod +x`) creates the DynamoDB table `jugaad_fixer` (`pk` String, on-demand, TTL `ttl`), the S3 bucket `jugaad-fixer` (ap-southeast-2) and the SQS queue `jugaad-followups`. The `fixer` service points boto3 at LocalStack via `AWS_ENDPOINT_URL` and sets `BEDROCK_ENABLED=false`.

Integration tests (skipped automatically when LocalStack is not reachable):

```bash
cd backend && pytest -m localstack      # LOCALSTACK_ENDPOINT defaults to http://localhost:4566
```

Notes: newer LocalStack images may need a free account token, so set `LOCALSTACK_AUTH_TOKEN` in your shell if the container refuses to start. Transcribe, Polly and Bedrock are not emulated; the free ladders (Groq, Gemini, ...) cover them locally.

## Safety policies (Cedar)

The safety rules are also written as AWS Cedar policies in `backend/app/policies/repair_safety.cedar`. They can only veto a home repair (stricter, never riskier). Each policy carries a plain-English reason and an escalation: stop, expert or warranty. `GET /api/policies` lists them, and `POLICY_ENABLED` toggles them.

## Strands Agents

With `STRANDS_ENABLED=true`, free-text conversation turns are handled by an AWS Strands agent running on Groq (OpenAI-compatible) with tools: read the case, search manuals, and choose an action (new info, still broken, steps, PDF, video, new problem, end). The deterministic graph executes the chosen action, and triage + Cedar still make every safety decision. Any Strands or model failure falls back to the built-in graph. Settings: `STRANDS_LADDER`, `STRANDS_MAX_TOOL_CALLS`, `STRANDS_TIMEOUT_S`. Enable it after a few test chats.

## Run locally

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate      # source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp ../.env.example .env                             # free setup: BEDROCK_ENABLED=false + GROQ_API_KEY + GEMINI_API_KEY (see "Running on free plans")
pytest                                              # no API keys needed
uvicorn app.main:app --reload
```

Talk to the agent without WhatsApp at `http://localhost:8000/docs` → `POST /dev/chat`; fetch the case's PDF with `GET /dev/guide?chat_id=dev:local`. Locally `WAHA_URL=http://waha:3000` doesn't resolve, so the site shows the bot as unreachable (expected). For the live page on a phone use HTTPS (your Easypanel domain or `cloudflared tunnel --url http://localhost:8000`).

## Setup

### 1. WhatsApp (WAHA)
1. Run WAHA (GOWS engine, `devlikeapro/waha:gows`) in the same Easypanel project as the API.
2. In the WAHA dashboard create a session (e.g. `default`) and scan its QR with **the bot's phone** (WhatsApp → Linked devices).
3. Set `WAHA_SESSION=<that name>` (and `WAHA_URL`, `WAHA_API_KEY`, `PUBLIC_BASE_URL`, `WEBHOOK_SECRET`) on the API. Optionally `BOT_NUMBER` (otherwise read from the session).
4. Done: within 60 s the API attaches its webhook (`message`, `session.status`) to that session and keeps your other webhooks. Force it with `POST /api/admin/sync?secret=<WEBHOOK_SECRET>`.

WAHA must be able to send media: the bot uses `sendFile` (PDF guide) and `sendVoice` (voice replies). The website at `/` shows a **Chat on WhatsApp** button and a QR for the `wa.me` link.

### 2. AWS
1. **EC2** (ap-south-1, t3.small or bigger) with Easypanel + WAHA; add the API as an App built from `backend/`, with a domain for HTTPS.
2. **Bedrock → Model access** (skip on the Free plan, use `BEDROCK_ENABLED=false`): enable **Amazon Nova Pro** and **Nova Lite** (the `apac.*` inference profiles used in ap-south-1) and, in **us-east-1**, **Nova Canvas**.
3. **S3**: create a bucket (set `S3_BUCKET`). **DynamoDB**: table `jugaad_fixer`, partition key `pk` (String), TTL attribute `ttl` (set `DYNAMODB_TABLE`).
4. Attach an **IAM role** to the instance with this policy (replace `BUCKET`, `ACCOUNT`, `TABLE_NAME`):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "Bedrock",
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:Converse"],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/amazon.nova-*",
        "arn:aws:bedrock:*:ACCOUNT:inference-profile/apac.amazon.nova-*"
      ]
    },
    {
      "Sid": "KnowledgeBase",
      "Effect": "Allow",
      "Action": "bedrock:Retrieve",
      "Resource": "arn:aws:bedrock:KB_REGION:ACCOUNT:knowledge-base/KB_ID"
    },
    {
      "Sid": "Transcribe",
      "Effect": "Allow",
      "Action": ["transcribe:StartTranscriptionJob", "transcribe:GetTranscriptionJob", "transcribe:DeleteTranscriptionJob"],
      "Resource": "*"
    },
    { "Sid": "Polly", "Effect": "Allow", "Action": "polly:SynthesizeSpeech", "Resource": "*" },
    {
      "Sid": "S3",
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::BUCKET/*"
    },
    {
      "Sid": "DynamoDB",
      "Effect": "Allow",
      "Action": ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:DeleteItem"],
      "Resource": "arn:aws:dynamodb:ap-south-1:ACCOUNT:table/TABLE_NAME"
    }
  ]
}
```

The ingestion script additionally needs `bedrock:StartIngestionJob`, `bedrock:GetIngestionJob` (on the knowledge base) and `s3:PutObject` on `BUCKET/kb/*`; run it from a laptop with admin credentials rather than widening the instance role.

Transcribe reads the voice note from (and writes its transcript to) `BUCKET/transcribe/` using the caller's permissions, so the S3 statement above is enough. No bucket policy is needed.

5. Optional: set up follow-up scheduling (see *Follow-ups & memory* above).
6. Paste the env vars from `.env.example` into Easypanel. Check `GET /api/diag?secret=<WEBHOOK_SECRET>`.

## Project layout

```
backend/app/
  main.py              FastAPI app, /api/diag, /dev/chat, /dev/guide
  runtime.py           Agent(store, notify, send_file)
  config.py  store.py  settings; DynamoDB + S3 (or in-memory)
  channels/waha.py     webhook (1:1 only, flood guard), media, voice, notify, send_file, WAHA session sync
  channels/site.py     website API: GET /api/bot, GET /api/impact
  web/index.html       landing page
  agent/               triage.py (decision engine) · brain.py (state machine) · prompts · case · warranty
  ai/                  bedrock.py · voice.py (Transcribe/Polly, Sarvam fallback) · gemini · groq · llm routing
  guide/               illustrated PDF guide
  knowledge/           repair_kb.yaml playbooks · rag.py (Bedrock Knowledge Base retrieval)
  live/                Gemini Live bridge + mobile call page
backend/scripts/       ingest_kb.py (iFixit / playbooks / PDFs -> S3 -> Knowledge Base)
backend/tests/         triage, conversation, WhatsApp channel, robustness
```

## Troubleshooting
- **`GET /api/diag?secret=<WEBHOOK_SECRET>`**: storage, S3, Bedrock config and availability, voice provider, API keys, Gemini models in use, WAHA version, session status and whether our webhook is attached.
- **Bot doesn't answer**: session status must be `WORKING`; check `webhook_ok` in diag and that WAHA can reach `PUBLIC_BASE_URL`.
- **Video call ends instantly**: the call page shows the reason (missing `GEMINI_API_KEY`, model, quota).
- **Phone says "couldn't link device"**: update the WAHA image.

## Roadmap
- [x] Repair history, follow-ups and "fixed it!" outcomes in DynamoDB
- [ ] Amazon product API for real part prices
- [ ] Book a technician from an expert verdict
- [ ] Per-user usage limits; CloudWatch latency dashboards
