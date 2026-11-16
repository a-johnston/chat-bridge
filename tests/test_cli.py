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
        "--cache-policy": ("stored successor commits", "lru"),
        "--cache-entries": ("Maximum number of stored response snapshots", "256"),
        "--cache-mib": ("MiB of serialized snapshots", "256"),
        "--max-payload-mib": ("wire bytes and decompressed bytes", "64"),
        "--max-upstream-mib": ("entire decoded SSE stream", "256"),
        "--heartbeat-interval": ("typed response.in_progress SSE keep-alives", "15"),
        "--cors-origin": ("Exact browser origin", "[]"),
        "--allow-remote-media-urls": (
            "Only enable with upstream URL/redirect restrictions",
            "False",
        ),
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


def test_help_uses_profile_upstream_default(cli_help):
    _, sections = cli_help(CHAT_BRIDGE_PROFILE="basalt")
    assert "(default: http://127.0.0.1:8091/v1)" in sections["--upstream"]


@pytest.mark.parametrize(
    "options,env,expected",
    [
        ([], {}, "http://127.0.0.1:8080/v1"),
        (["--profile", "basalt"], {}, "http://127.0.0.1:8091/v1"),
        ([], {"CHAT_BRIDGE_PROFILE": "basalt"}, "http://127.0.0.1:8091/v1"),
        (["--profile", "generic"], {"CHAT_BRIDGE_PROFILE": "basalt"}, "http://127.0.0.1:8080/v1"),
        (["--profile", "basalt"], {"CHAT_BRIDGE_UPSTREAM": "http://env/v1"}, "http://env/v1"),
        (
            ["--profile", "basalt", "--upstream", "http://cli/v1"],
            {"CHAT_BRIDGE_UPSTREAM": "http://env/v1"},
            "http://cli/v1",
        ),
    ],
)
def test_cli_upstream_precedence(cli_help, monkeypatch, options, env, expected):
    captured = []
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        "chat_bridge.__main__.create_app", lambda settings: captured.append(settings)
    )
    monkeypatch.setattr("chat_bridge.__main__.uvicorn.run", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["chat-bridge", *options])
    main()
    assert captured[0].upstream_url == expected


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


def test_cli_wires_exposure_controls_and_disables_proxy_trust(cli_help, monkeypatch):
    captured = {}
    app = object()

    def create(settings):
        captured["settings"] = settings
        return app

    def run(actual_app, **kwargs):
        assert actual_app is app
        captured["uvicorn"] = kwargs

    monkeypatch.setenv("CHAT_BRIDGE_API_KEY", "key")
    monkeypatch.setattr("chat_bridge.__main__.create_app", create)
    monkeypatch.setattr("chat_bridge.__main__.uvicorn.run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chat-bridge",
            "--profile",
            "basalt",
            "--cors-origin",
            "https://a.example",
            "--cors-origin",
            "https://b.example",
            "--heartbeat-interval",
            "10",
            "--max-upstream-mib",
            "1024",
            "--max-payload-mib",
            "32",
            "--allow-remote-media-urls",
        ],
    )
    main()
    settings = captured["settings"]
    assert settings.upstream_url == "http://127.0.0.1:8091/v1"
    assert settings.api_key == "key" and settings.cache_policy == "lru"
    assert settings.cors_origins == ("https://a.example", "https://b.example")
    assert settings.allow_remote_media_urls and settings.heartbeat_interval == 10
    assert settings.max_upstream_bytes == 1024 * 1024 * 1024
    assert settings.max_body_bytes == 32 * 1024 * 1024
    assert captured["uvicorn"]["proxy_headers"] is False


@pytest.mark.parametrize(
    "options",
    [
        ["--host", "0.0.0.0"],
        ["--cors-origin", "https://a.example"],
        ["--heartbeat-interval", "0"],
        ["--heartbeat-interval", "nan"],
        ["--heartbeat-interval", "inf"],
        ["--max-upstream-mib", "0"],
    ],
)
def test_cli_rejects_unsafe_or_invalid_settings(cli_help, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["chat-bridge", *options])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
