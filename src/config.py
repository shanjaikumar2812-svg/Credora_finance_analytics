"""Configuration and environment loader for CRDA-RISK-2024."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure consistent structured logging across all src modules."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("credora_risk")


def _fallback_parse_yaml(text: str) -> Dict[str, Any]:
    """Minimal YAML parser fallback when PyYAML is not installed."""
    root: Dict[str, Any] = {}
    section: Dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" "):
            key = line.rstrip(":").strip()
            root[key] = {}
            section = root[key]
        elif section is not None and ":" in line:
            k, v = line.strip().split(":", 1)
            val = v.strip().strip('"').strip("'")
            if val.lower() in ("null", "none", ""):
                parsed: Any = None
            elif val.lower() == "true":
                parsed = True
            elif val.lower() == "false":
                parsed = False
            else:
                try:
                    parsed = int(val)
                except ValueError:
                    try:
                        parsed = float(val)
                    except ValueError:
                        parsed = val
            section[k.strip()] = parsed
    return root


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load config.yaml and .env variables."""
    load_dotenv(PROJECT_ROOT / ".env")
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        cfg = yaml.safe_load(text)
    else:
        cfg = _fallback_parse_yaml(text)
    return cfg


def resolve_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to the project root (no hardcoded absolute paths)."""
    p = Path(rel_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_database_url(pooled: bool = False) -> str | None:
    """Return a PostgreSQL connection string from environment or Streamlit secrets."""
    load_dotenv(PROJECT_ROOT / ".env")
    names = ("DATABASE_URL_POOLED", "DATABASE_URL") if pooled else ("DATABASE_URL",)
    try:
        import streamlit as st
    except ImportError:  # pragma: no cover
        st = None

    for name in names:
        url = os.getenv(name)
        if not url and st is not None:
            try:
                url = st.secrets.get(name)
            except FileNotFoundError:
                continue
        if url is not None and not isinstance(url, str):
            raise TypeError(f"{name} must be a string")
        if url and url.strip():
            return url.strip()
    return None
