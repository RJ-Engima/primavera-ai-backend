from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(slots=True, frozen=True)
class AiTarget:
    profile: Literal["cloud", "local"]
    provider: str
    model: str
    base_url: str
    api_key: str


class Settings(BaseSettings):
    """Application settings loaded from environment variables and root .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://rajesh@localhost:5432/primavera_ai"
    )

    # Default OpenAPI Source
    default_openapi_url: str = (
        "https://docs.oracle.com/cd/F37125_01/English/Integration_Documentation/rest_api/openapi.json"
    )
    default_system_name: str = "primavera_p6"

    # AI Chat Provider Configuration
    ai_third_party_enabled: bool = False
    ai_default_profile: Literal["local", "cloud"] = "local"
    ai_provider: Literal["groq", "openai", "gemini", "openai_compatible", "ollama"] = "groq"
    ai_model: str = "openai/gpt-oss-120b"
    ai_base_url: str = "https://api.groq.com/openai/v1"
    ai_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"
    ollama_fast_model: str = ""
    ollama_complex_model: str = ""
    ai_difficulty_routing: bool = True
    ollama_think: bool = False
    ollama_num_ctx: int = 16384
    ai_auto_fallback_local: bool = True

    # Embedding Configuration
    embedding_provider: Literal[
        "fastembed_local", "openai", "openai_compatible", "gemini"
    ] = "fastembed_local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_dimensions: int = 384

    # Execution & Optional Live Primavera P6 Integration
    execution_mode: Literal["mock", "live"] = "mock"
    p6_live_enabled: bool = False
    p6_allow_writes: bool = False
    p6_base_url: str = ""
    p6_auth_type: Literal["session_cookie", "bearer", "basic", "none"] = "session_cookie"
    p6_database_name: str = ""
    p6_auth_token: str = ""
    p6_bearer_token: str = ""
    p6_username: str = ""
    p6_password: str = ""
    p6_login_path: str = "/login"
    p6_verify_ssl: bool = True
    http_timeout_seconds: float = 15.0
    max_response_bytes: int = 1_048_576

    # MCP 2.x & Governance
    mcp_tool_profile: Literal["basic", "review", "full"] = "basic"
    audit_hmac_secret: str = ""

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8008
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    session_secret_key: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_ai_api_key(self) -> str:
        if self.ai_provider == "ollama":
            return "ollama"
        if self.ai_api_key:
            return self.ai_api_key
        if self.ai_provider == "groq":
            return self.groq_api_key
        if self.ai_provider == "openai":
            return self.openai_api_key
        if self.ai_provider == "gemini":
            return self.gemini_api_key
        return ""

    @property
    def cloud_ai_configured(self) -> bool:
        if not self.ai_third_party_enabled:
            return False
        if self.ai_provider == "ollama":
            return bool(self.groq_api_key or self.openai_api_key or self.gemini_api_key)
        return bool(self.resolved_ai_api_key.strip())

    @property
    def local_ai_configured(self) -> bool:
        return bool(self.ollama_base_url.strip() and self.ollama_model.strip())

    def resolve_ai_target(
        self,
        profile: Literal["auto", "cloud", "local"] = "auto",
        *,
        model_override: str | None = None,
    ) -> AiTarget:
        effective = (
            self.ai_default_profile
            if profile == "auto"
            else profile
        )
        if not self.ai_third_party_enabled:
            effective = "local"
        if effective == "local" or (self.ai_provider == "ollama" and effective != "cloud"):
            default_local = (
                self.ai_model
                if self.ai_provider == "ollama" and self.ai_model.strip()
                else self.ollama_model
            )
            local_model = (model_override or "").strip() or default_local
            return AiTarget(
                profile="local",
                provider="ollama",
                model=local_model,
                base_url=self.ollama_base_url,
                api_key="ollama",
            )

        # Cloud target
        if self.ai_provider != "ollama":
            return AiTarget(
                profile="cloud",
                provider=self.ai_provider,
                model=self.ai_model,
                base_url=self.ai_base_url,
                api_key=self.resolved_ai_api_key,
            )

        # If AI_PROVIDER=ollama in .env, allow switching to cloud if a cloud key exists
        if self.groq_api_key:
            return AiTarget(
                profile="cloud",
                provider="groq",
                model="openai/gpt-oss-120b",
                base_url="https://api.groq.com/openai/v1",
                api_key=self.groq_api_key,
            )
        if self.openai_api_key:
            return AiTarget(
                profile="cloud",
                provider="openai",
                model="gpt-4o-mini",
                base_url="",
                api_key=self.openai_api_key,
            )
        if self.gemini_api_key:
            return AiTarget(
                profile="cloud",
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                api_key=self.gemini_api_key,
            )
        return AiTarget(
            profile="cloud",
            provider=self.ai_provider,
            model=self.ai_model,
            base_url=self.ai_base_url,
            api_key="",
        )

    @property
    def live_p6_ready(self) -> bool:
        if not self.p6_live_enabled or not self.p6_base_url.strip():
            return False
        if self.p6_auth_type == "session_cookie":
            has_creds = bool(self.p6_auth_token.strip()) or bool(
                self.p6_username.strip() and self.p6_password.strip()
            )
            return has_creds
        if self.p6_auth_type == "bearer":
            return bool(self.p6_bearer_token.strip())
        if self.p6_auth_type == "basic":
            return bool(self.p6_username.strip() and self.p6_password.strip())
        return True

    @property
    def default_execution_mode(self) -> Literal["mock", "live"]:
        if self.live_p6_ready:
            return "live"
        return "mock"


@lru_cache
def get_settings() -> Settings:
    return Settings()
