from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Upstream provider. Defaults target a local Ollama; any OpenAI-compatible
    # server works (vLLM, or OpenAI with base_url=https://api.openai.com/v1).
    provider_name: str = "ollama"
    provider_base_url: str = "http://localhost:11434/v1"
    provider_api_key: str = ""  # Ollama ignores it; OpenAI needs it
    provider_timeout_s: float = 60.0  # max wait for an answer (or between stream chunks)
    provider_connect_timeout_s: float = 5.0  # fail fast when the provider is down

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    database_url: str = "postgresql://llmgw:llmgw@localhost:5432/llmgw"
    redis_url: str = "redis://localhost:6379/0"
    kafka_bootstrap_servers: str = "localhost:9092"

    gateway_api_keys: str = "dev-local-key"

    @property
    def valid_api_keys(self) -> set[str]:
        return {k.strip() for k in self.gateway_api_keys.split(",") if k.strip()}


settings = Settings()
