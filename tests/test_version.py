"""Tests for package version consistency."""

from __future__ import annotations

import importlib.metadata

import llm_breaker


def test_version_matches_installed_metadata() -> None:
    assert llm_breaker.__version__ == importlib.metadata.version("llm-breaker")
