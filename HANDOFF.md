# Handoff: business-number WhatsApp + AWS-first AI + PDF guides

**Status:** code complete, not deployed. Tests: `109 passed, 2 skipped` (`cd backend && pytest`). All AWS and WAHA calls are stubbed in tests, so nothing has run against real WAHA, Bedrock, Transcribe, Polly, S3 or the Knowledge Base yet.

Verified by hand (outside the tests): the ffmpeg video helpers (re-encode, frame grab, audio extraction, silent clip) with a real ffmpeg, and `scripts/ingest_kb.py` against the real iFixit API (dry run). The PDF still hasn't been rendered (needs Pango, i.e. the Docker image).

## What changed

### 1. WhatsApp: one bot number for everyone
- **Before:** each user linked their own WhatsApp with a QR code on our site, and the bot lived in their "Message yourself" chat with a wake word.
- **Now:** we run **one WAHA session** on our number (`WAHA_SESSION`). Anyone who messages that number talks to the bot, and each sender gets their own conversation (`wa:<session>:<chat_id>`).
- The bot drops groups, channels, status updates, its own messages and other sessions. A flood guard caps each chat at 15 messages a minute.
- While it works, the user sees blue ticks and "typing…".
- Removed: per-user QR linking (`connect.py`), multi-session, wake word / "bye", and the self-chat and LID detection.
- The website (`/`) now shows a **Chat on WhatsApp** button and a QR code for the bot's `wa.me` link (`GET /api/bot`).

### 2. AI moved to AWS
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

### 6. Grounded guides (Bedrock Knowledge Base)
- Triage still decides; the guide planner then retrieves repair-manual passages (`app/knowledge/rag.py`) from a Bedrock Knowledge Base (iFixit guides, curated playbooks, manufacturer PDFs) and writes steps **no deeper than the verdict's access depth**.
- The PDF ends with a **Sources** section (title, URL, licence) of the passages actually used; the WhatsApp caption mentions it. iFixit is CC BY-NC-SA 3.0 (non-commercial, attribution).
- No `KB_ID`, a slow KB (6 s) or an error means no passages and the guide is built exactly as before.
- **Code:** `app/knowledge/rag.py`, `app/guide/planner.py`, `backend/scripts/ingest_kb.py`.

## Deploy checklist

1. **AWS console**
   - [ ] Bedrock → Model access: enable **Nova Pro** and **Nova Lite** in **ap-south-1**, and **Nova Canvas** in **us-east-1**.
   - [ ] S3 bucket → set `S3_BUCKET`.
   - [ ] DynamoDB table (`pk` String, TTL `ttl`) → set `DYNAMODB_TABLE`.
   - [ ] Attach the IAM policy in `README.md` → *Setup → AWS* to the EC2 instance role (now includes `bedrock:Retrieve` on the KB).
   - [ ] Knowledge Base: run `python backend/scripts/ingest_kb.py --playbooks --ifixit` (creds + `S3_BUCKET`), create the KB in the Bedrock console (S3 prefix `kb/`, Titan Text Embeddings V2, S3 Vectors), run the script again with `--sync --kb-id ... --data-source-id ...`, then set `KB_ID` (and `KB_REGION` if the KB is in another region).
2. **WAHA**
   - [ ] Create a session in the dashboard and scan it with the bot's phone.
   - [ ] Set `WAHA_SESSION` to that session's name.
   - [ ] Confirm your WAHA version can use `sendFile` and `sendVoice`.
3. **Env vars:** copy every group from `.env.example`. These are new:
   - Bedrock: `BEDROCK_MODEL`, `BEDROCK_FAST_MODEL`, `BEDROCK_IMAGE_REGION`
   - Voice: `VOICE_PROVIDER`
   - Guide: `GUIDE_*`
   - LLM/video: `LLM_PRIMARY`, `BEDROCK_VIDEO_MODEL`, `VIDEO_MAX_SECONDS`
   - Knowledge Base: `KB_ID`, `KB_REGION`, `KB_RESULTS`, `KB_MIN_SCORE`, `KB_S3_PREFIX`
   - `BOT_NUMBER`

   These are gone: `WAHA_MULTI_SESSION`, `MAX_SESSIONS`.
4. **Rebuild the image.** The Dockerfile now installs Pango + `fonts-noto-core` for the PDF, so the image is about 150 MB bigger.
5. **Webhook:** it attaches itself within 60 s. To force it, call `POST /api/admin/sync?secret=<WEBHOOK_SECRET>`.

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
4. **Expected timings:** diagnosis ~2–5 s; voice notes +5–20 s (Transcribe is a batch job); the PDF arrives ~30–90 s after the verdict.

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
