# Handoff: business-number WhatsApp + AWS-first AI + PDF guides

**Status:** code complete, not deployed. Tests: `157 passed, 2 skipped` (`cd backend && pytest`). All AWS and WAHA calls are stubbed in tests, so nothing has run against real WAHA, Bedrock, Transcribe, Polly, S3 or the Knowledge Base yet.

Verified by hand (outside the tests): the ffmpeg video helpers (re-encode, frame grab, audio extraction, silent clip) with a real ffmpeg, and `scripts/ingest_kb.py` against the real iFixit API (dry run). The PDF still hasn't been rendered (needs Pango, i.e. the Docker image).

## Running on free plans

The AWS account is on the **Free plan**: Bedrock returns "Operation not allowed", so Nova, Nova Canvas and Knowledge Bases are unavailable, and Gemini/Groq are free tier. The bot is built to run entirely on free services with `BEDROCK_ENABLED=false`:

- **Groq:** text, vision, Whisper speech-to-text (`GROQ_API_KEY`).
- **Gemini / Gemma on one free key** (`GEMINI_API_KEY`): video diagnosis, vision fallback, camera watcher; Gemini Live for the call.
- **Pollinations** images (`app/ai/images.py`): free, keyless, gets the **text prompt only** (never the user's photo). A guide step without an image renders a numbered placeholder panel; the cover shows just the user's photo.
- **Built-in manual search** (`app/knowledge/rag.py`): BM25 over the curated playbooks plus `app/knowledge/corpus/*.md` and `KB_LOCAL_DIR`; no Bedrock Knowledge Base. Normalised score = share of the best hit x idf-weighted query coverage, so `KB_MIN_SCORE` still applies.
- **AWS free tier:** DynamoDB, S3, EventBridge Scheduler, SQS (+ Transcribe/Polly if the plan allows; `GET /api/diag/ai?secret=...` shows what works).

Copy-paste env (`GROQ_SEARCH_MODEL` empty because `groq/compound` returns 404):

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

**Bake iFixit guides into the image:** `cd backend && python scripts/ingest_kb.py --playbooks --ifixit --local`, commit `backend/app/knowledge/corpus/`, redeploy (the Dockerfile copies `app/`). iFixit is CC BY-NC-SA 3.0; attribution is kept in each document and the PDF's Sources.

**Expect and handle:** free-tier rate limits. A failing provider/model goes on a cooldown and the ladder moves to the next one; Pollinations cools down 60 s after 429/5xx/timeout; if everything is rate-limited the user gets an "overloaded, try again in a few minutes" message. Switching to Bedrock later is `BEDROCK_ENABLED=true` plus the ladders (and optionally `KB_ID`).

**Polls, better pictures, new vision model.**

- **Tap-to-choose menus (`USE_POLLS=true`, default).** Menus ("What next?", yes/no, ...) are sent as native WhatsApp polls (WAHA `sendPoll`); a tap arrives as a `poll.vote` webhook event (the bot subscribes to it automatically within a minute of starting) and is handled exactly like typing that option. Set `USE_POLLS=false` for numbered text options; they are also the automatic fallback when `sendPoll` fails.
- **Cloudflare Workers AI images (free).** Create a free Cloudflare account, open My Profile -> API Tokens -> Create Token -> the "Workers AI" template, and copy the token. The account id is in the dashboard URL (`dash.cloudflare.com/<ACCOUNT_ID>/...`). Set `CF_ACCOUNT_ID` and `CF_API_TOKEN` (model: `CF_IMAGE_MODEL`, default FLUX schnell). Every step then gets its own picture within the free daily allowance (an exhausted allowance rests for an hour). Only the text prompt is sent, never your photo.
- **Nano Banana (`GEMINI_IMAGE_MODEL`).** Edits the user's real photo into each step, so the pictures show *their* item. The Gemini API has no free tier for image models, so this needs a paid Gemini key; leave it empty on free plans.
- **`IMAGE_LADDER=bedrock,gemini-image,cloudflare,pollinations`** is the default; unconfigured providers are skipped. With no Cloudflare keys only the cover is illustrated (keyless Pollinations allows one image per ~45 s) and the other steps get numbered panels.
- **`GROQ_VISION_MODEL=qwen/qwen3.8-27b`** is the new default for photo diagnosis, because Llama 4 Scout was retired.

Everything below that mentions Bedrock, Nova Canvas or the Knowledge Base applies **when Bedrock is enabled**.

## What changed

### 1. WhatsApp: one bot number for everyone
- **Before:** each user linked their own WhatsApp with a QR code on our site, and the bot lived in their "Message yourself" chat with a wake word.
- **Now:** we run **one WAHA session** on our number (`WAHA_SESSION`). Anyone who messages that number talks to the bot, and each sender gets their own conversation (`wa:<session>:<chat_id>`).
- The bot drops groups, channels, status updates, its own messages and other sessions. A flood guard caps each chat at 15 messages a minute.
- While it works, the user sees blue ticks and "typing…".
- Removed: per-user QR linking (`connect.py`), multi-session, wake word / "bye", and the self-chat and LID detection.
- The website (`/`) now shows a **Chat on WhatsApp** button and a QR code for the bot's `wa.me` link (`GET /api/bot`).

### 2. AI moved to AWS (when Bedrock is enabled; otherwise the free ladders above)
| Job | Service | Code |
|---|---|---|
| Photo diagnosis, replies, translation | **Amazon Bedrock**: Nova Pro (vision) and Nova Lite (fast text), via the Converse API | `app/ai/bedrock.py`, `app/ai/llm.py` |
| "Simulated" repair illustrations | **Amazon Nova Canvas**, image variation of the user's own photo (us-east-1) | `bedrock.generate_image` |
| Voice note → text | **Amazon Transcribe** with automatic language detection (10 Indian languages) | `app/ai/aws_voice.py` |
| Voice replies | **Amazon Polly** neural voice (Kajal: Hindi + Indian English) | `app/ai/aws_voice.py` |
| Photos, PDFs, Transcribe input | **S3** | `app/store.py` |
| Conversations, links | **DynamoDB** | `app/store.py` |

- **Fallbacks:** if Bedrock fails (no credentials or no model access), a circuit breaker switches to Groq/Gemini for 5 minutes, if those keys are set. Voice falls back to Sarvam when `SARVAM_API_KEY` is set.
- **Still on Gemini:** only the **live video call** (Gemini Live), because AWS has no live-video model.

### 3. Illustrated PDF repair guide (new)
On a home-fix verdict (🟢 / 🟡), the bot builds a PDF in the background (~30–90 s) and sends it as a WhatsApp document.
- **Cover:** the user's real photo next to an AI "simulated" image of the problem, plus the verdict, tools, parts, Amazon link and a safety box.
- **Step pages:** one card per step, each with an AI illustration, the instruction and a caution.
- **End:** how to test the repair, and when to stop and call an expert.
- **Language:** written in the user's language. Noto fonts cover the Indian scripts.
- **Matches the chat:** the guide's steps are reused for the step-by-step mode in chat.
- **Fallbacks:** if `sendFile` fails, the bot sends an S3 link instead. If PDF rendering fails, it sends the steps as text. Building is capped at 3 minutes.
- **Code:** `app/guide/` (`planner.py`, `illustrate.py`, `pdf.py`).

### 4. Cleaner WhatsApp messages
- Short messages and a compact verdict card (at most 3 reasons and 3 safety points).
- Numbered replies in every state; words still work:

  | State | Replies |
  |---|---|
  | Home-fix verdict | 1 step-by-step · 2 video call · 3 new problem |
  | Expert verdict | 1 video call · 2 new problem |
  | During the repair | 1 next step · 2 video · 3 new problem |
  | After the repair | 1 fixed · 2 still broken · 3 new problem |

- Any time: `video`, `new`, `pdf`/`guide` (resends the PDF).
- Replies come in the user's language. A voice note gets a voice reply.
- A conversation silent for 2 hours starts fresh.

### 5. Video diagnosis
- The bot now understands **WhatsApp videos** using Amazon Nova video understanding (`BEDROCK_VIDEO_MODEL`, empty = `BEDROCK_MODEL`; clips longer than `VIDEO_MAX_SECONDS` are trimmed).
- Flow: download → trim/re-encode with ffmpeg if > 20 MB or too long → in parallel, grab a frame (used as the reference photo for the PDF's AI images) and transcribe any speech in the clip → diagnose from video + transcript. Expect ~15–35 s per clip.
- Only Amazon Nova accepts video on Bedrock. If you point `BEDROCK_MODEL` at a Claude profile, set `BEDROCK_VIDEO_MODEL` to a Nova one.
- `LLM_PRIMARY=bedrock|gemini` chooses the first LLM (Gemini Flash is stronger at photo perception, Bedrock keeps it all-AWS). The other is the automatic fallback.
- **Decide with data:** `python scripts/compare_models.py photos/` runs your own photos through both providers with the bot's real prompt and triage, and prints verdicts, confidence and latency side by side (`--csv out.csv` to save).

### 6. Grounded guides (built-in search, or Bedrock Knowledge Base when enabled)
- Triage still decides; the guide planner then retrieves repair-manual passages (`app/knowledge/rag.py`) from a Bedrock Knowledge Base (iFixit guides, curated playbooks, manufacturer PDFs) and writes steps **no deeper than the verdict's access depth**.
- The PDF ends with a **Sources** section (title, URL, licence) of the passages actually used; the WhatsApp caption mentions it. iFixit is CC BY-NC-SA 3.0 (non-commercial, attribution).
- No `KB_ID` (or `BEDROCK_ENABLED=false`) uses the built-in BM25 index instead; a Bedrock KB error falls back to it too. No matching passage means the guide is built exactly as before.
- **Code:** `app/knowledge/rag.py`, `app/knowledge/corpus.py` (shared document builders), `app/guide/planner.py`, `backend/scripts/ingest_kb.py` (`--local` writes into `app/knowledge/corpus/`).

### 7. Follow-ups, memory & impact
- **Follow-ups:** after every verdict the bot checks in on WhatsApp on **day 1, 3 and 7** (`FOLLOWUP_DAYS`), only between 9:00 and 21:00 local time (`FOLLOWUP_WINDOW`, `TIMEZONE=Asia/Kolkata`). Numbered replies: 1 fixed · 2 still broken · 3 need help. Day 7 ends with "if anything else breaks, just type *jugaad*". Users can reply *stop* to opt out. `FOLLOWUPS_ENABLED` toggles it.
- **Scheduling:** **Amazon EventBridge Scheduler → Amazon SQS** when `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN` and `FOLLOWUP_SCHEDULER_ROLE_ARN` are set (one-time `at()` schedules that delete themselves; the app long-polls the queue). Otherwise an in-app scheduler is used (pending follow-ups are kept in DynamoDB, so they survive restarts; with in-memory storage they are lost).
- **Memory:** a per-user profile in DynamoDB keeps past repairs (item, fault, verdict, outcome). Returning users get "Welcome back! Last time we fixed your table fan", and the diagnosis knows their history. Typing *jugaad* anytime opens a conversation.
- **Impact:** public `GET /api/impact` returns repairs, fixed, fix rate, estimated ₹ saved (`TECHNICIAN_VISIT_INR` minus part cost for fixed DIY repairs), estimated kg of e-waste avoided, users, verdicts by tier and dangerous situations stopped. The website shows it as a live section under the hero (hidden until the endpoint answers).

### 8. Cedar policies, Strands Agents, LocalStack
- **Cedar:** the safety rules are mirrored as Cedar policies (`backend/app/policies/repair_safety.cedar`). They can only veto (never make a repair riskier), with a plain-English reason and an escalation (stop / expert / warranty). `GET /api/policies` lists them; `POLICY_ENABLED` toggles.
- **Strands:** `STRANDS_ENABLED=true` lets an AWS Strands agent (Groq, tools: read case, search manuals, choose action) pick the action for free-text turns. The deterministic graph executes it; triage + Cedar still decide safety; any failure falls back to the built-in graph. Settings: `STRANDS_LADDER`, `STRANDS_MAX_TOOL_CALLS`, `STRANDS_TIMEOUT_S`. Default is off.
- **LocalStack (optional, dev only):** `docker compose -f docker-compose.localstack.yml up --build`; `pytest -m localstack` runs the store integration tests (skipped when unreachable). See README → Quick start.

## Deploy checklist

1. **AWS console** (skip the Bedrock/Knowledge Base items on the Free plan; see "Running on free plans")
   - [ ] Bedrock → Model access: enable **Nova Pro** and **Nova Lite** in **ap-south-1**, and **Nova Canvas** in **us-east-1**.
   - [ ] S3 bucket → set `S3_BUCKET`.
   - [ ] DynamoDB table (`pk` String, TTL `ttl`) → set `DYNAMODB_TABLE`.
   - [ ] Attach the IAM policy in `docs/deployment.md` → *3. AWS* to the EC2 instance role (now includes `bedrock:Retrieve` on the KB).
   - [ ] Knowledge Base: run `python backend/scripts/ingest_kb.py --playbooks --ifixit` (creds + `S3_BUCKET`), create the KB in the Bedrock console (S3 prefix `kb/`, Titan Text Embeddings V2, S3 Vectors), run the script again with `--sync --kb-id ... --data-source-id ...`, then set `KB_ID` (and `KB_REGION` if the KB is in another region).
   - [ ] Follow-ups: create the SQS queue `jugaad-followups` and the EventBridge Scheduler role, add the scheduler/SQS permissions to the EC2 instance role (`docs/deployment.md` → *6. Follow-ups*), then set `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN`, `FOLLOWUP_SCHEDULER_ROLE_ARN`. Skip it to use the in-app scheduler.
2. **WAHA**
   - [ ] Create a session in the dashboard and scan it with the bot's phone.
   - [ ] Set `WAHA_SESSION` to that session's name.
   - [ ] Confirm your WAHA version can use `sendFile` and `sendVoice`.
3. **Env vars:** copy every group from `.env.example`. These are new:
   - Bedrock: `BEDROCK_MODEL`, `BEDROCK_FAST_MODEL`, `BEDROCK_IMAGE_REGION`
   - Voice: `VOICE_PROVIDER`
   - Guide: `GUIDE_*`
   - LLM/video: `LLM_PRIMARY`, `BEDROCK_VIDEO_MODEL`, `VIDEO_MAX_SECONDS`
   - Free plan: `BEDROCK_ENABLED`, `TEXT_LADDER`, `VISION_LADDER`, `VIDEO_LADDER`, `WATCH_LADDER`, `STT_LADDER`, `TTS_LADDER`, `IMAGE_LADDER`, `GEMMA_MODEL`, `GROQ_VISION_MODEL`, `GROQ_STT_MODEL`, `KB_LOCAL_DIR`
   - Knowledge Base: `KB_ID`, `KB_REGION`, `KB_RESULTS`, `KB_MIN_SCORE`, `KB_S3_PREFIX`
   - `BOT_NUMBER`
   - Follow-ups: `FOLLOWUPS_ENABLED`, `FOLLOWUP_DAYS`, `FOLLOWUP_WINDOW`, `TIMEZONE`, `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN`, `FOLLOWUP_SCHEDULER_ROLE_ARN`, `TECHNICIAN_VISIT_INR`

   These are gone: `WAHA_MULTI_SESSION`, `MAX_SESSIONS`.
4. **Rebuild the image.** The Dockerfile now installs Pango + `fonts-noto-core` for the PDF, so the image is about 150 MB bigger.
5. **Webhook:** it attaches itself within 60 s. To force it, call `POST /api/admin/sync?secret=<WEBHOOK_SECRET>`.

## Optional checks
- [ ] Open `/api/policies` and confirm the Cedar policies are listed.
- [ ] Try `STRANDS_ENABLED=true` via `/dev/chat` or WhatsApp for a few chats, then keep it or revert to `false`.
- [ ] LocalStack is optional (local development only).

## Verify after deploy
1. **Health check:** `GET /api/diag?secret=<WEBHOOK_SECRET>`. Expect Bedrock `available: true`, storage `dynamodb`, the WAHA session `WORKING` and `webhook_ok: true`.
2. **PDF render check:** the PDF has **never been rendered** (Windows has no Pango).
   - `POST /dev/chat` with a photo until you get a home-fix verdict.
   - Open `GET /dev/guide?chat_id=dev:local`.
   - Check the layout and the Hindi/Devanagari text.
3. **From another phone, send the bot:**
   - a photo of something broken (e.g. a keyboard with a stuck key) → questions → verdict → PDF
   - a Hindi voice note → Hindi voice reply
   - `2` → video call link
   - a short video of the fault → diagnosis
   - with `KB_ID` set: open the PDF and check the **Sources** section (iFixit title, URL, licence) and the "Based on real repair manuals" chip on the cover
4. **Follow-ups and impact:**
   - After a verdict, confirm a schedule appears in the **EventBridge Scheduler** console (one per follow-up day) and that it deletes itself after firing.
   - Check the follow-up message arrives inside the 9:00 to 21:00 window, reply `1`, then check `GET /api/impact`: `fixed` and `repairs` go up and the website's impact section updates within 60 s.
   - Message again from the same phone: expect the "Welcome back" line. Reply *stop*: no more follow-ups.
   - To test quickly without waiting a day, set `FOLLOWUP_DAYS` to `1` and inspect the schedule in the console (only use fractional days if the backend supports them).
5. **Expected timings:** diagnosis ~2–5 s; voice notes +5–20 s (Transcribe is a batch job); the PDF arrives ~30–90 s after the verdict.

## Known limits / next steps
- **Voice replies:** Polly only speaks Hindi and English. Other languages get a text reply unless Sarvam is configured.
- **Model IDs:** the `apac.amazon.nova-*` inference profiles are assumed. If your account lists different IDs, set `BEDROCK_MODEL` and `BEDROCK_FAST_MODEL`.
- **PDF vs chat steps:** if the user taps **1** before the PDF arrives, the chat steps are planned separately (also grounded in the Knowledge Base) and can differ from the PDF.
- **Media in:** stickers, documents and locations get a "send a photo or short video" hint.
- **iFixit search relevance** is loose (searching "keyboard" also returns laptop guides). Retrieval score filtering + the planner's "only if it matches THIS item" rule handle it; curate `--ifixit` terms for better results.
- **Ideas:**
  - Transcribe Streaming for faster voice notes.
  - CloudWatch metrics for time per stage.
  - "Owner takeover": pause the bot in a chat when you reply by hand.
