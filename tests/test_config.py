import pytest
from pydantic import ValidationError

from app.config import Secrets, Settings, database_url, libpq_url
from tests.conftest import make_settings


def test_repo_config_loads():
    s = Settings()  # config.yaml
    assert s.llm.active in s.llm.profiles
    assert {"ollama", "sglang"} <= set(s.llm.profiles)
    assert s.embeddings.index.type == "ivfflat"


def test_committed_config_ships_dry_run():
    """The config in git sends nothing; turning dry run off is a local, deliberate edit."""
    import subprocess

    import yaml

    try:
        committed = subprocess.run(
            ["git", "show", "HEAD:config.yaml"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert yaml.safe_load(committed)["outreach"]["dry_run"] is True


def test_env_override_switches_runtime(monkeypatch):
    monkeypatch.setenv("AGENTOS_LLM__ACTIVE", "sglang")
    assert Settings().llm.profile.base_url.endswith(":30000/v1")


def test_unknown_active_profile_rejected():
    with pytest.raises(ValidationError):
        Settings(llm={"active": "nope", "profiles": {}})


def test_thinking_resolution():
    s = make_settings()
    assert s.thinking.for_node("chat") is True
    assert s.thinking.for_node("router") is False
    assert s.thinking.for_node("unknown") is False
    s.thinking.enabled = False
    assert s.thinking.for_node("chat") is False


def test_database_url_precedence():
    s = make_settings()
    assert database_url(s, Secrets(_env_file=None)) == s.db.url
    parts = Secrets(_env_file=None, postgres_user="u", postgres_password="p@ss", postgres_db="d")
    assert database_url(s, parts) == "postgresql+psycopg://u:p%40ss@localhost:5432/d"
    full = Secrets(_env_file=None, database_url="postgresql://a:b@h:1/x")
    assert database_url(s, full) == "postgresql+psycopg://a:b@h:1/x"
    assert libpq_url(database_url(s, full)) == "postgresql://a:b@h:1/x"


def test_blank_and_placeholder_secrets_are_unset():
    sec = Secrets(_env_file=None, langfuse_public_key="", langfuse_secret_key="REPLACE_ME")
    assert not sec.langfuse_configured
