import re
import sys

import pytest

from chat_bridge.__main__ import main


@pytest.fixture
def cli_help(monkeypatch, capsys):
    for name in (
        "CHAT_BRIDGE_UPSTREAM",
        "CHAT_BRIDGE_PROFILE",
        "CHAT_BRIDGE_MODEL",
        "CHAT_BRIDGE_API_KEY",
        "CHAT_BRIDGE_UPSTREAM_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["chat-bridge", "--help"])

    def run(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(SystemExit) as exit_info:
            main()
        assert exit_info.value.code == 0
        captured = capsys.readouterr()
        assert not captured.err
        sections = {}
        for section in re.split(r"\n(?=  --)", captured.out):
            match = re.match(r"  (--[\w-]+)", section)
            if match:
                # argparse may wrap hyphenated model IDs across lines.
                sections[match[1]] = " ".join(re.sub(r"(?<=-)\n\s*", "", section).split())
        return captured.out, sections

    return run


def test_help_describes_all_options_and_defaults(cli_help):
    output, sections = cli_help()
    expected = {
        "--upstream": ("base URL", "http://127.0.0.1:8080/v1"),
        "--profile": ("Backend translation preset", "generic"),
        "--model": ("Optional fallback model ID", "None"),
        "--host": ("Listen address", "127.0.0.1"),
        "--port": ("Listen TCP port", "8090"),
        "--cache-policy": ("stored successor commits", "replace"),
        "--cache-entries": ("Maximum number of stored response snapshots", "256"),
        "--cache-mib": ("MiB of serialized snapshots", "256"),
        "--max-payload-mib": ("request wire bytes and decompressed bytes", "64"),
        "--timeout": ("not a total generation deadline", "600"),
        "--media": ("None keeps profile defaults", "None"),
    }
    assert sections.keys() == expected.keys()
    for option, (description, default) in expected.items():
        assert description in sections[option]
        assert f"(default: {default})" in sections[option]
    assert "Does not load a model" in sections["--model"]
    assert "automatically discover a default" in sections["--model"]
    assert "--media '' disables all media" in sections["--media"]
    assert "Environment variables:" in output
    assert "Run one worker" in output


def test_help_uses_environment_defaults_without_exposing_keys(cli_help):
    output, sections = cli_help(
        CHAT_BRIDGE_UPSTREAM="http://localhost:1234/v1",
        CHAT_BRIDGE_PROFILE="basalt",
        CHAT_BRIDGE_MODEL="local-model",
        CHAT_BRIDGE_API_KEY="secret-bridge-token",
        CHAT_BRIDGE_UPSTREAM_API_KEY="secret-upstream-token",
    )
    assert "(default: http://localhost:1234/v1)" in sections["--upstream"]
    assert "(default: basalt)" in sections["--profile"]
    assert "(default: local-model)" in sections["--model"]
    assert "CHAT_BRIDGE_API_KEY" in output and "CHAT_BRIDGE_UPSTREAM_API_KEY" in output
    assert "secret-bridge-token" not in output and "secret-upstream-token" not in output
