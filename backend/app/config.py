from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Public HTTPS URL of this backend (used for live-call links). Camera access needs HTTPS.
    public_base_url: str = "http://localhost:8000"
    # Shared secret WAHA must send as ?secret=... on the webhook URL.
    webhook_secret: str = ""

    # WAHA (WhatsApp HTTP API)
    waha_url: str = "http://localhost:3000"
    waha_api_key: str = ""
    waha_session: str = "default"          # used only when waha_multi_session is false
    waha_multi_session: bool = True        # one WAHA session per user (free since WAHA 2026.6.1)
    max_sessions: int = 50                 # cap on linked users, protects the EC2 box

    # Gemini (vision + live video/voice)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_live_model: str = "gemini-4-live"
    gemini_live_voice: str = "Kore"

    # Groq (fast text LLM, OpenAI-compatible endpoint)
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_search_model: str = "groq/compound"

    # Sarvam (Indian-language STT/TTS for WhatsApp voice notes)
    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_tts_speaker: str = ""  # empty = model default; speaker ids are model-specific

    # AWS (optional - falls back to in-memory storage when unset)
    aws_region: str = "ap-south-1"
    dynamodb_table: str = ""
    s3_bucket: str = ""

    # Agent behaviour
    diagnosis_confidence_threshold: float = 0.75
    max_diagnostic_questions: int = 4
    live_link_ttl_minutes: int = 30
    # Camera watcher: the live agent continues on its own once the user does what it asked on camera.
    live_camera_watch: bool = True
    live_watch_interval_seconds: float = 1.0
    live_watch_max_seconds: float = 20.0
    live_watch_timeout_seconds: float = 4.0    # per vision check; a slow answer is a useless answer
    live_watch_fallback_seconds: float = 6.0   # no verdict by then -> ask the live agent to look itself
    gemini_watch_model: str = ""               # empty = fastest available (flash-lite first)
    # Self-chat mode: the bot sleeps until the user types the wake word, and dozes off after this.
    active_timeout_minutes: int = 120


@lru_cache
def get_settings() -> Settings:
    return Settings()
