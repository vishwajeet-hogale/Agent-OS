"""Settings: config.yaml (structure, non-secret) + .env (secrets), overridable by env vars.

Structured overrides use the AGENTOS_ prefix and `__` nesting, e.g. AGENTOS_LLM__ACTIVE=sglang.
Secrets are read by their plain names (LANGFUSE_SECRET_KEY, DATABASE_URL, POSTGRES_*).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("AGENTOS_CONFIG", ROOT / "config.yaml"))
ENV_PATH = Path(os.environ.get("AGENTOS_ENV_FILE", ROOT / ".env"))

ThinkingControl = Literal["auto", "reasoning_effort", "chat_template_kwargs", "no_think", "none"]
StructuredMode = Literal["auto", "json_schema", "validate_retry"]


class LLMProfile(BaseModel):
    base_url: str
    model: str
    api_key: str = "local"
    thinking_control: ThinkingControl = "auto"
    structured_output: StructuredMode = "auto"


class LLMSettings(BaseModel):
    active: str
    profiles: dict[str, LLMProfile]
    max_concurrency: int = Field(1, ge=1)
    request_timeout_s: float = 180
    retries: int = Field(2, ge=0)
    temperature: float = 0.2
    classify_temperature: float = 0.0
    fallback: str | None = None

    @field_validator("fallback")
    @classmethod
    def _none_string(cls, v: str | None) -> str | None:
        return None if v in (None, "", "none") else v

    @model_validator(mode="after")
    def _active_exists(self) -> LLMSettings:
        if self.active not in self.profiles:
            raise ValueError(f"llm.active={self.active!r} is not one of {sorted(self.profiles)}")
        if self.fallback and self.fallback not in self.profiles:
            raise ValueError(f"llm.fallback={self.fallback!r} is not a profile")
        return self

    @property
    def profile(self) -> LLMProfile:
        return self.profiles[self.active]


class ThinkingSettings(BaseModel):
    enabled: bool = True
    show_in_ui: bool = True
    max_thinking_tokens: int = Field(1024, ge=0)
    per_node: dict[str, bool] = Field(default_factory=dict)

    def for_node(self, node: str) -> bool:
        """thinking.enabled AND per_node[node]; unknown nodes default to off."""
        return self.enabled and self.per_node.get(node, False)


class EmbeddingProfile(BaseModel):
    base_url: str
    model: str
    dim: int
    api_key: str = "local"
    query_prefix: str = ""
    document_prefix: str = ""


class EmbeddingIndex(BaseModel):
    type: Literal["ivfflat"] = "ivfflat"
    probes: int = 4


class EmbeddingSettings(BaseModel):
    active: str
    profiles: dict[str, EmbeddingProfile]
    index: EmbeddingIndex = EmbeddingIndex()

    @model_validator(mode="after")
    def _active_exists(self) -> EmbeddingSettings:
        if self.active not in self.profiles:
            raise ValueError(f"embeddings.active={self.active!r} is not a profile")
        return self

    @property
    def profile(self) -> EmbeddingProfile:
        return self.profiles[self.active]


class DBSettings(BaseModel):
    url: str
    backup_dir: Path = Path("./backups")
    backup_keep: int = 14


class ResumePickSettings(BaseModel):
    """Which resume from paths.resumes goes with a cold email (see outreach/resume_pick.py).

    Variants are named by what follows the common file-name prefix (VishwajeetHogale*Perception*.pdf
    -> "Perception"). A variant named after the person's company wins; then `focus` (variant ->
    words in their title); then `sector_focus`; then the closest by meaning; then `default`.
    Variants not in `focus`/`default` are only used for their company or when I name them.
    """

    enabled: bool = True
    folders: list[Path] = Field(default_factory=list)  # default: [paths.resumes]
    default: str = "General"
    focus: dict[str, list[str]] = Field(default_factory=dict)
    sector_focus: dict[str, str] = Field(default_factory=dict)
    template_for: dict[str, str] = Field(default_factory=dict)  # variant -> template hint
    rename: str | None = None  # attachment file name, e.g. "Me{company}.pdf"; None keeps it


class OutreachSettings(BaseModel):
    dry_run: bool = True
    max_sends_per_day: int = 15
    follow_up_days: list[int] = [5, 10]
    reach_out_again_days: int = 7  # a fresh first email to someone already emailed, after this
    resume: ResumePickSettings = Field(default_factory=ResumePickSettings)


class PathSettings(BaseModel):
    resumes: Path | None = None
    interviews: Path | None = None
    linkedin_pdfs: Path | None = None
    skills: Path = Path("./skills")
    memory_file: Path = Path("./memory.md")
    allowlist: list[Path] = Field(default_factory=list)

    @field_validator("resumes", "interviews", "linkedin_pdfs", "skills", "memory_file")
    @classmethod
    def _expand(cls, v: Path | None) -> Path | None:
        return _resolve(v) if v is not None else None

    @field_validator("allowlist")
    @classmethod
    def _expand_all(cls, v: list[Path]) -> list[Path]:
        return [_resolve(p) for p in v]


class OrchestratorSettings(BaseModel):
    intent_threshold: float = 0.5  # accept an intent at or above this confidence
    confirm_threshold: float = 0.3  # between this and intent_threshold: ask me to confirm
    max_ask_rounds: int = 3


class InboxSettings(BaseModel):
    lookback_days: int = 3  # how far back the inbox watcher reads
    max_threads: int = 100
    max_classify: int = 25  # replies classified per run
    ooo_delay_days: int = 7  # an out-of-office reply pushes the next follow-up this far


class SectorSettings(BaseModel):
    """A named group of companies, e.g. autonomous_vehicles. Company entries match as
    case-insensitive substrings of contacts.company; prefix with '=' for an exact match."""

    aliases: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)


class ChatMemorySettings(BaseModel):
    """Long-term memory of chat sessions: every chat turn is stored and searchable."""

    enabled: bool = True
    max_turn_chars: int = 4000  # longer turns are truncated before storing
    exclude_intents: list[str] = Field(default_factory=list)  # turns with these are not stored
    auto_recall: bool = True  # general chat searches past chats on every message
    recall_k: int = 4
    min_similarity: float = 0.55  # vector hits below this are ignored unless keywords match
    recall_chars: int = 2400  # budget for recalled snippets in a prompt
    session_idle_minutes: int = 60  # a session is summarized once idle this long
    session_min_turns: int = 2


class MCPServerSettings(BaseModel):
    """One stdio MCP server. Tools register as `<server>.<tool>`."""

    command: str
    env: dict[str, str] = Field(default_factory=dict)  # values may be ${VAR} from .env
    # side effect per tool name; tools not listed get `default_side_effect`
    side_effects: dict[str, Literal["read", "write", "external"]] = Field(default_factory=dict)
    default_side_effect: Literal["read", "write", "external"] = "external"
    # read_only: every tool is forced to `read` and tools that look like writes are dropped
    read_only: bool = False
    redact: dict[str, list[str]] = Field(default_factory=dict)  # tool -> args/result keys to hide
    timeout_s: float = 60.0


class LangfuseSettings(BaseModel):
    enabled: bool = True
    user_id: str = "me"
    trace_drafts: bool = False


class LoggingSettings(BaseModel):
    dir: Path = Path("./logs")

    @field_validator("dir")
    @classmethod
    def _expand(cls, v: Path) -> Path:
        return _resolve(v)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTOS_",
        env_nested_delimiter="__",
        env_file=ENV_PATH,
        extra="ignore",
        yaml_file=CONFIG_PATH,
    )

    llm: LLMSettings
    thinking: ThinkingSettings = ThinkingSettings()
    embeddings: EmbeddingSettings
    db: DBSettings
    outreach: OutreachSettings = OutreachSettings()
    inbox: InboxSettings = InboxSettings()
    paths: PathSettings = PathSettings()
    mcp: dict[str, MCPServerSettings | None] = Field(default_factory=dict)
    schedule: dict[str, str] = Field(default_factory=dict)
    langfuse: LangfuseSettings = LangfuseSettings()
    logging: LoggingSettings = LoggingSettings()
    orchestrator: OrchestratorSettings = OrchestratorSettings()
    chat_memory: ChatMemorySettings = ChatMemorySettings()
    sectors: dict[str, SectorSettings] = Field(default_factory=dict)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # precedence: explicit init > process env > .env > config.yaml
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )


class Secrets(BaseSettings):
    """Secrets from .env / process env, by their conventional names. Blank means unset."""

    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    database_url: SecretStr | None = None
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    postgres_host: str | None = None
    postgres_port: int | None = None
    postgres_db: str | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str | None = None
    langfuse_tracing_environment: str | None = None
    coldmail_app_path: str | None = None
    gmail_token_path: str | None = None
    google_oauth_client_id: str | None = None
    google_oauth_client_secret: SecretStr | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        if isinstance(v, str) and (not v.strip() or "REPLACE" in v):
            return None
        return v

    @property
    def langfuse_configured(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def _resolve(p: Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (ROOT / p).resolve()


def database_url(settings: Settings, secrets: Secrets) -> str:
    """SQLAlchemy URL (postgresql+psycopg://...). DATABASE_URL > POSTGRES_* > config."""
    if secrets.database_url:
        url = secrets.database_url.get_secret_value()
    elif secrets.postgres_user:
        pw = secrets.postgres_password.get_secret_value() if secrets.postgres_password else "agent"
        url = (
            f"postgresql+psycopg://{quote(secrets.postgres_user)}:{quote(pw)}"
            f"@{secrets.postgres_host or 'localhost'}:{secrets.postgres_port or 5432}"
            f"/{secrets.postgres_db or 'agentos'}"
        )
    else:
        url = settings.db.url
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def libpq_url(sqlalchemy_url: str) -> str:
    """Plain libpq conninfo URL for psycopg / LangGraph's Postgres saver and store."""
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


@lru_cache
def get_secrets() -> Secrets:
    return Secrets()
