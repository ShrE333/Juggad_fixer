# Deployment guide

Everything you need to run Jugaad Fixer in production. Start with [Running on free plans](#1-running-on-free-plans) if your AWS account is on the Free plan (Bedrock unavailable). The full list of settings, with one-line comments, is in [`.env.example`](../.env.example).

- [1. Running on free plans](#1-running-on-free-plans)
- [2. WhatsApp (WAHA)](#2-whatsapp-waha)
- [3. AWS: EC2, DynamoDB, S3, IAM](#3-aws-ec2-dynamodb-s3-iam)
- [4. Redis (sessions and cache)](#4-redis-sessions-and-cache)
- [5. Step illustrations](#5-step-illustrations)
- [6. Follow-ups: EventBridge Scheduler + SQS](#6-follow-ups-eventbridge-scheduler--sqs)
- [7. Repair manuals: built-in search or Bedrock Knowledge Bases](#7-repair-manuals-built-in-search-or-bedrock-knowledge-bases)
- [8. Going paid: Bedrock](#8-going-paid-bedrock)
- [9. Checks and troubleshooting](#9-checks-and-troubleshooting)

---

## 1. Running on free plans

On the AWS **Free plan**, Bedrock returns `ValidationException: Operation not allowed`, so Nova, Nova Canvas and Knowledge Bases are unavailable. Set `BEDROCK_ENABLED=false` and the bot runs on free tiers:

| Job | Free provider |
|---|---|
| Text replies, photo diagnosis, voice-note transcription (Whisper) | **Groq** (`GROQ_API_KEY`) |
| Video diagnosis, vision fallback, camera watcher | **Gemini / Gemma** on one free `GEMINI_API_KEY` (Gemma has its own, larger quota) |
| Live video call | **Gemini Live** (same key) |
| Step illustrations | **Cloudflare Workers AI** (free account) or **Pollinations** (keyless, cover image only) |
| Repair manuals | **Built-in BM25 search** over our playbooks and `app/knowledge/corpus/` |
| Storage, sessions, follow-ups | **DynamoDB, S3** (AWS free tier), **Redis**, in-app scheduler or EventBridge Scheduler + SQS |
| Voice replies | **Amazon Polly** if your plan allows it, else Sarvam, else text only |

Minimal free-plan settings:

```env
BEDROCK_ENABLED=false
GROQ_API_KEY=<free Groq key>
GEMINI_API_KEY=<free Google AI Studio key>
GROQ_VISION_MODEL=qwen/qwen3.8-27b
GROQ_SEARCH_MODEL=
KB_ID=
STT_LADDER=groq,aws,sarvam
TTS_LADDER=aws,sarvam
IMAGE_LADDER=cloudflare,pollinations
USE_POLLS=true
```

The provider ladders (`TEXT_LADDER`, `VISION_LADDER`, `VIDEO_LADDER`, `WATCH_LADDER`) default to free-first orders and skip anything unconfigured.

**How it degrades:** each provider has per-minute and per-day quotas. When one runs out, the ladder moves to the next, and that provider rests on a cooldown (longer for daily quotas) instead of slowing every message. If every provider is rate-limited, the user gets a polite "I'm a bit overloaded, send that again in a minute". A guide without pictures still ships, with numbered panels. A photo that can't be analysed gets a text-only answer.

## 2. WhatsApp (WAHA)

The bot runs on **one WhatsApp number** linked to WAHA (GOWS engine). It is strict: nobody gets any response (no reply, no blue ticks, no typing, no media download) until they type **jugaad**.

1. Run WAHA (`devlikeapro/waha:gows`) in the same Easypanel project as the API. If WAHA is reachable from the internet, set `WHATSAPP_API_KEY` on WAHA and the same value as `WAHA_API_KEY` on the API.
2. In the WAHA dashboard, create a session (e.g. `default`) and scan its QR with the bot's phone (WhatsApp → Linked devices) within about a minute. The status must be **WORKING**.
3. Set `WAHA_SESSION=<that name>`, `WAHA_URL` (internal, e.g. `http://whatsapp_waha:3000`), `WAHA_API_KEY`, `PUBLIC_BASE_URL` and a random `WEBHOOK_SECRET`. `BOT_NUMBER` is optional; otherwise it's read from the session.
4. Within 60 s the API attaches its webhook (`message`, `poll.vote`, `session.status`) and keeps any other webhooks. Force it with `POST /api/admin/sync?secret=<WEBHOOK_SECRET>`.

WAHA must be allowed to send media: the bot uses `sendFile` (PDF guide), `sendVoice` (voice replies) and `sendPoll` (tap-to-choose menus; `USE_POLLS=false` falls back to numbered text).

Session settings: `SESSION_TIMEOUT_MINUTES` (default 15), `SESSION_END_NOTICE`, `CASE_RESUME_HOURS` (default 72).

## 3. AWS: EC2, DynamoDB, S3, IAM

1. **EC2** (t3.small or bigger) running Easypanel with WAHA. Add the API as an App built from `backend/` (Dockerfile), with a domain for HTTPS (the camera needs HTTPS).
2. **DynamoDB:** table `jugaad_fixer`, partition key `pk` (String), TTL attribute `ttl`. Set `DYNAMODB_TABLE`.
3. **S3:** a bucket in the same region. Set `S3_BUCKET` and `AWS_REGION`.
4. **IAM role** on the instance (replace `REGION`, `ACCOUNT`, `BUCKET`, `TABLE_NAME`). Drop the Bedrock statements on the Free plan:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DynamoDB",
      "Effect": "Allow",
      "Action": ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:DeleteItem"],
      "Resource": "arn:aws:dynamodb:REGION:ACCOUNT:table/TABLE_NAME"
    },
    {
      "Sid": "S3",
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::BUCKET/*"
    },
    {
      "Sid": "Transcribe",
      "Effect": "Allow",
      "Action": ["transcribe:StartTranscriptionJob", "transcribe:GetTranscriptionJob", "transcribe:DeleteTranscriptionJob"],
      "Resource": "*"
    },
    { "Sid": "Polly", "Effect": "Allow", "Action": "polly:SynthesizeSpeech", "Resource": "*" },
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
      "Resource": "arn:aws:bedrock:REGION:ACCOUNT:knowledge-base/KB_ID"
    }
  ]
}
```

Transcribe reads voice notes from, and writes transcripts to, `BUCKET/transcribe/` using the caller's permissions, so no bucket policy is needed.

5. Paste the settings from `.env.example` into Easypanel and deploy.

## 4. Redis (sessions and cache)

`REDIS_URL` holds:
- live sessions (`jf:sess:*`, auto-expiring)
- webhook de-dup (`jf:seen:*`)
- the flood guard (`jf:flood:*`)
- poll mappings (`jf:poll:*`)
- a 30-day translation cache (`jf:l10n:*`), which saves free-tier AI quota

On Easypanel, add a **Redis** service in the same project and set `REDIS_URL=redis://default:<password>@<redis-service>:6379`.

Without Redis, the app uses in-memory state: sessions reset on restart, but cases and memory stay in DynamoDB.

## 5. Step illustrations

`IMAGE_LADDER` (default `bedrock,gemini-image,cloudflare,pollinations`) is tried in order, and unconfigured providers are skipped. Every prompt describes the user's actual item (colour, shape, brand marks), so all the pictures show the same object.

- **Cloudflare Workers AI (free, recommended):**
  1. In the Cloudflare dashboard, go to AI → Workers AI → *Use REST API* → *Create a Workers AI API Token*.
  2. Set `CF_ACCOUNT_ID` and `CF_API_TOKEN`. Every step then gets a picture within the free daily allowance.
  3. Only the text prompt is sent, never the user's photo.
- **Pollinations (keyless):** the free tier allows about 1 image per 45 s per network, so only the cover is illustrated. `POLLINATIONS_API_KEY` lifts the limit.
- **Nano Banana (`GEMINI_IMAGE_MODEL`):** edits the user's real photo into each step. The Gemini API has no free tier for image models, so this needs a paid key.
- **Nova Canvas:** used when Bedrock is enabled (`BEDROCK_IMAGE_REGION`, default us-east-1).

## 6. Follow-ups: EventBridge Scheduler + SQS

After every verdict, the bot checks in on **day 1, 3 and 7** (`FOLLOWUP_DAYS`), only between 9:00 and 21:00 in `TIMEZONE` (`FOLLOWUP_WINDOW`). Replies come as tap-to-choose polls. Users opt out with *stop reminders*.

Without the settings below, an in-app scheduler runs, with pending follow-ups stored in DynamoDB so they survive restarts. To use AWS scheduling instead:

1. **SQS:** create a standard queue `jugaad-followups`. Note its URL and ARN.
2. **Scheduler role:** an IAM role trusted by `scheduler.amazonaws.com`, allowed `sqs:SendMessage` on the queue.

```json
{ "Version": "2012-10-17", "Statement": [{ "Effect": "Allow",
  "Principal": { "Service": "scheduler.amazonaws.com" }, "Action": "sts:AssumeRole" }] }
```

3. **Instance role additions:**

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": ["scheduler:CreateSchedule", "scheduler:DeleteSchedule"],
      "Resource": "arn:aws:scheduler:REGION:ACCOUNT:schedule/default/jf-*" },
    { "Effect": "Allow", "Action": "iam:PassRole", "Resource": "arn:aws:iam::ACCOUNT:role/SCHEDULER_ROLE_NAME",
      "Condition": { "StringEquals": { "iam:PassedToService": "scheduler.amazonaws.com" } } },
    { "Effect": "Allow", "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"],
      "Resource": "arn:aws:sqs:REGION:ACCOUNT:jugaad-followups" }
  ]
}
```

4. Set `FOLLOWUP_QUEUE_URL`, `FOLLOWUP_QUEUE_ARN` and `FOLLOWUP_SCHEDULER_ROLE_ARN`. After a verdict, a one-time `at()` schedule appears in the EventBridge Scheduler console and deletes itself after firing.

## 7. Repair manuals: built-in search or Bedrock Knowledge Bases

PDF and chat steps are grounded in real manuals. They never go deeper than the safety verdict allows, and the PDF lists its sources.

**Built-in search (default, free).** A BM25 index over the curated playbooks plus any Markdown in `backend/app/knowledge/corpus/` (and `KB_LOCAL_DIR`). Bake in iFixit guides:

```bash
cd backend
python scripts/ingest_kb.py --playbooks --ifixit --local
git add app/knowledge/corpus && git commit -m "Add repair manual corpus"
```

iFixit content is **CC BY-NC-SA 3.0**: attribution, non-commercial use. The PDF shows each source and licence.

**Bedrock Knowledge Bases (when Bedrock is enabled).**
1. Upload the corpus to S3: `python scripts/ingest_kb.py --playbooks --ifixit`.
2. In the Bedrock console, create a knowledge base:
   - data source: S3, prefix `kb/`
   - embeddings: Titan Text Embeddings V2
   - vector store: S3 Vectors (avoid OpenSearch Serverless's always-on cost).
3. Sync: `python scripts/ingest_kb.py --sync --kb-id <KB_ID> --data-source-id <DS_ID>`.
4. Set `KB_ID` (and `KB_REGION` if different). If the KB errors, the app falls back to the built-in index.

## 8. Going paid: Bedrock

1. Set `BEDROCK_ENABLED=true` and make sure the account has access to Amazon Nova Pro and Nova Lite (the `apac.*` inference profiles), plus Nova Canvas in us-east-1.
2. Put `bedrock` first in the ladders where you want it, and optionally set `KB_ID`.
3. `BEDROCK_VIDEO_MODEL` must be a Nova model, because Claude models on Bedrock don't accept video.

Nothing else changes.

## 9. Checks and troubleshooting

- `GET /api/diag/ai?secret=<WEBHOOK_SECRET>` makes a live test call to every AI, voice and vision provider and shows ✅ or the exact error (invalid model, quota, access denied).
- `GET /api/diag?secret=<WEBHOOK_SECRET>` shows:
  - storage, Redis, WAHA session status and `webhook_ok`
  - breakers and cooldowns
  - the last 30 errors (no phone numbers or message text)
  - Cedar policy status, and Strands status under `extras`.
- `GET /api/policies` publicly lists the Cedar safety policies.
- **Bot doesn't answer:** the session must be `WORKING`, `webhook_ok` must be true, and the user must type **jugaad** first.
- **Video call ends instantly:** the call page shows the reason (missing `GEMINI_API_KEY`, model, quota).
- **Phone says "couldn't link device":** update the WAHA image.
