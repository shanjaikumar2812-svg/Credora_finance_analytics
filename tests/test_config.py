import streamlit

from src import config


def test_get_database_url_reads_streamlit_secrets(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("DATABASE_URL_POOLED", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(
        streamlit,
        "secrets",
        {
            "DATABASE_URL_POOLED": " postgresql://pooled ",
            "DATABASE_URL": "postgresql://direct",
        },
    )

    assert config.get_database_url(pooled=True) == "postgresql://pooled"
    assert config.get_database_url() == "postgresql://direct"


def test_get_database_url_prefers_environment_variables(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("DATABASE_URL_POOLED", "postgresql://environment")
    monkeypatch.setattr(
        streamlit,
        "secrets",
        {"DATABASE_URL_POOLED": "postgresql://secrets"},
    )

    assert config.get_database_url(pooled=True) == "postgresql://environment"


def test_get_database_url_returns_none_when_secrets_are_unavailable(monkeypatch):
    class MissingSecrets:
        def get(self, key):
            raise FileNotFoundError

    monkeypatch.setattr(config, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(streamlit, "secrets", MissingSecrets())

    assert config.get_database_url() is None
