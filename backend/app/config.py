from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Public HTTPS URL of this backend (used for live-call links). Camera access needs HTTPS.
    public_base_url: str = "http://localhost:8000"
    # Shared secret WAHA must send as ?secret=... on the webhook URL.
    webhook_secret: str = ""

    # WAHA (WhatsApp HTTP API). One session = the Jugaad Fixer WhatsApp number; anyone who
    # messages that number talks to the bot.
    waha_url: str = "http://localhost:3000"
    waha_api_key: str = ""
    waha_session: str = "default"
    # Shown on the website ("Chat on WhatsApp"). Empty = read it from the WAHA session.
    bot_number: str = ""

    # ---- AWS (primary AI + storage) ------------------------------------------------
    aws_region: str = "ap-south-1"
    dynamodb_table: str = ""               # empty = in-memory storage (local dev)
    s3_bucket: str = ""                    # photos, PDF guides, Transcribe input
    # Amazon Bedrock (Converse API). Any Converse-capable model / inference profile id works,
    # e.g. a Claude inference profile from your Bedrock console.
    bedrock_region: str = ""               # empty = aws_region
    bedrock_model: str = "apac.amazon.nova-pro-v1:0"        # vision + reasoning turns
    bedrock_fast_model: str = "apac.amazon.nova-lite-v1:0"  # text-only turns, translation
    # Amazon Nova Canvas (image generation) isn't in every region - us-east-1 has it.
    bedrock_image_region: str = "us-east-1"
    bedrock_image_model: str = "amazon.nova-canvas-v1:0"
    # Which LLM goes first for diagnosis/text: "bedrock" or "gemini". The other is the automatic fallback.
    llm_primary: str = "bedrock"           # legacy switch; the ladders below take precedence when set
    # ---- Provider ladders (free-plan friendly). Each is tried in order; failures/quota hits fall through.
    # Names: groq, groq-vision, gemma, gemini-lite, gemini, bedrock.
    text_ladder: str = "groq,gemini-lite,gemma,gemini,bedrock"
    vision_ladder: str = "groq-vision,gemma,gemini-lite,gemini,bedrock"
    video_ladder: str = "gemini-lite,gemini,bedrock"   # then automatically: a few frames through vision_ladder
    watch_ladder: str = "gemma,groq-vision,gemini-lite,gemini,bedrock"
    bedrock_enabled: bool = True           # false = never call Bedrock (e.g. AWS Free plan: "Operation not allowed")
    # Video diagnosis needs a video-capable Bedrock model (Amazon Nova). Empty = bedrock_model.
    bedrock_video_model: str = ""
    video_max_seconds: int = 60            # longer clips are trimmed before analysis
    # Bedrock Knowledge Base with repair manuals (iFixit guides, manufacturer PDFs) for grounded guides.
    kb_id: str = ""                        # empty = no retrieval
    kb_region: str = ""                    # empty = bedrock_region_name
    kb_local_dir: str = ""                 # extra Markdown docs for the built-in search index (no Bedrock KB needed)
    kb_results: int = 5
    kb_min_score: float = 0.35             # drop weakly-related passages
    kb_s3_prefix: str = "kb/"              # where scripts/ingest_kb.py uploads documents in s3_bucket
    # Voice notes: "aws" = Amazon Transcribe (STT) + Amazon Polly (TTS), "sarvam" = Sarvam AI.
    # The other provider is used as a fallback when its key/config is present.
    voice_provider: str = "aws"
    stt_ladder: str = "aws,groq,sarvam"     # voice notes -> text
    tts_ladder: str = "aws,sarvam"          # voice replies
    polly_voice_hi: str = "Kajal"          # neural, speaks Hindi and Indian English
    polly_voice_en: str = "Kajal"

    # ---- Illustrated PDF repair guide ---------------------------------------------
    guide_enabled: bool = True
    guide_images: bool = True              # AI step illustrations
    # Step illustrations, tried in order; unconfigured entries are skipped.
    # gemini-image = Nano Banana (needs a PAID Gemini key: no free API tier), cloudflare = Workers AI FLUX (free daily
    # allowance with a free account), pollinations = keyless free tier (1 image / 45 s -> cover only). Text prompts only
    # leave the server for cloudflare/pollinations; only gemini-image/bedrock may receive the user's photo.
    image_ladder: str = "bedrock,gemini-image,cloudflare,pollinations"
    gemini_image_model: str = ""           # e.g. a Nano Banana model id; empty = skip
    cf_account_id: str = ""                # Cloudflare Workers AI (free): account id
    cf_api_token: str = ""                 # API token with "Workers AI" permission
    cf_image_model: str = "@cf/black-forest-labs/flux-1-schnell"
    pollinations_api_key: str = ""         # optional; without it the free tier allows ~1 image/45 s -> cover image only
    guide_max_steps: int = 7

    # ---- Optional non-AWS providers (fallbacks / live video call) ------------------
    # Gemini: only needed for the live video call (Gemini Live) and as an LLM fallback.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_lite_model: str = ""            # cheap 2nd-tier text model with its own free quota; empty = auto-resolve a "flash-lite", "off" = disabled
    gemini_watch_model: str = ""           # camera-watcher vision model; empty = the lite model, "off" = use the main text model
    gemma_model: str = "gemma-3-27b-it"    # served on the same Gemini key, separate (larger) free quota, reads images
    gemini_live_model: str = "gemini-4-live"
    gemini_live_voice: str = "Kore"

    # Groq (OpenAI-compatible) - optional fallback LLM + web search for warranty lookup.
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_search_model: str = ""            # web-search model for warranty lookup; empty = skip (groq/compound now 404s)
    groq_vision_model: str = "qwen/qwen3.8-27b"   # image input (Llama 4 Scout was retired in 2026); empty = skip
    groq_stt_model: str = "whisper-large-v3-turbo"                          # free voice-note transcription

    # Sarvam - optional voice fallback (broader Indian-language TTS than Polly).
    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_tts_speaker: str = ""  # empty = model default; speaker ids are model-specific

    # ---- Follow-ups, memory, impact ------------------------------------------------
    followups_enabled: bool = True
    followup_days: str = "1,3,7"           # days after a verdict to check in on WhatsApp
    followup_window: str = "9-21"          # only send between these hours (local time)
    timezone: str = "Asia/Kolkata"
    # Amazon EventBridge Scheduler -> SQS. All three set = AWS scheduling; empty = in-app scheduler.
    followup_queue_url: str = ""
    followup_queue_arn: str = ""
    followup_scheduler_role_arn: str = ""  # role EventBridge Scheduler assumes to send to the queue
    # Impact estimates (shown on the website): what a technician visit typically costs.
    technician_visit_inr: int = 500

    # Agent behaviour
    diagnosis_confidence_threshold: float = 0.75
    max_diagnostic_questions: int = 4
    live_link_ttl_minutes: int = 30
    # Camera watcher: the live agent continues on its own once the user does what it asked on camera.
    live_camera_watch: bool = True
    live_watch_interval_seconds: float = 2.0
    live_watch_max_checks: int = 8         # vision checks per watch (each one costs a Gemini request)
    live_watch_max_seconds: float = 20.0
    # A conversation that has been silent this long starts fresh on the next message.
    active_timeout_minutes: int = 120      # legacy; sessions now use session_timeout_minutes
    # ---- Safety policies (Cedar) ---------------------------------------------------
    # Auditable Cedar policies that can only VETO a home-repair verdict (stricter, never riskier).
    policy_enabled: bool = True
    # ---- Strands Agents (AWS open-source agent SDK) for free-text conversation turns ----
    # Tools wrap our deterministic triage/graph actions; any failure falls back to the built-in graph.
    strands_enabled: bool = False
    strands_ladder: str = "groq,gemini"    # tool-calling models only (Gemma can't call tools)
    strands_max_tool_calls: int = 4
    strands_timeout_s: float = 25.0

    # WhatsApp polls as tap-to-choose menus (WAHA sendPoll + poll.vote). False = numbered text options.
    use_polls: bool = True

    # ---- Sessions (strict wake word) ----------------------------------------------
    # Nobody gets ANY response (no reply, no blue ticks, no typing) until they type the wake word.
    session_timeout_minutes: int = 15      # an active session ends after this much silence
    session_end_notice: bool = True        # tell the user when their session times out
    case_resume_hours: int = 72            # "jugaad" within this window resumes the unfinished repair
    # Redis (optional): live sessions, webhook de-dup, flood guard, translation cache. Empty = in-memory.
    redis_url: str = ""

    @property
    def bedrock_region_name(self) -> str:
        return self.bedrock_region or self.aws_region


@lru_cache
def get_settings() -> Settings:
    return Settings()
