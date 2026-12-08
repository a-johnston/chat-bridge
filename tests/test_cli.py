import re
import sys

import pytest

from chat_bridge import Settings
from chat_bridge.__main__ import main


@pytest.fixture
def cli_help(monkeypatch, capsys):
    for name in (
        "CHAT_BRIDGE_UPSTREAM",
        "CHAT_BRIDGE_PROFILE",
        "CHAT_BRIDGE_MODEL",
        "CHAT_BRIDGE_API_KEY",
        "CHAT_BRIDGE_KEYSTORE",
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
        "--cache-branches": ("Maximum number of stored conversation branches", "256"),
        "--cache-mib": ("counting shared conversation prefixes once", "256"),
        "--max-payload-mib": ("wire bytes and decompressed bytes", "256"),
        "--max-upstream-mib": ("entire decoded SSE stream", "256"),
        "--heartbeat-interval": ("typed response.in_progress SSE keep-alives", "15"),
        "--api-key": ("Bridge API key that clients must send", "CHAT_BRIDGE_API_KEY"),
        "--generate-api-key": ("Generate a random bridge API key", "None"),
        "--keystore": ("Require managed keys", "False"),
        "--keystore-path": ("Keystore that --keystore reads", "None"),
        "--allow-unauthenticated": ("Accept requests from any client", "False"),
        "--cors-origin": ("Exact browser origin", "[]"),
        "--allow-remote-media-urls": (
            "Only enable with upstream URL/redirect restrictions",
            "False",
        ),
        "--timeout": ("not a total generation deadline", "600"),
        "--media": ("None forwards all media", "None"),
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


def test_default_payload_limit_takes_a_full_history_resend():
    # A client that lost its chain resends everything; match Basalt's own 256 MiB default.
    assert Settings().max_body_bytes == 256 * 1024 * 1024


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
    assert settings.api_key == "key" and settings.cache_branches == 256
    assert settings.media is None
    assert settings.cors_origins == ("https://a.example", "https://b.example")
    assert settings.allow_remote_media_urls and settings.heartbeat_interval == 10
    assert settings.max_upstream_bytes == 1024 * 1024 * 1024
    assert settings.max_body_bytes == 32 * 1024 * 1024
    assert captured["uvicorn"]["proxy_headers"] is False


def no_server(*args, **kwargs):
    raise AssertionError("uvicorn.run must not be reached")


@pytest.mark.parametrize(
    "options",
    [
        ["--host", "0.0.0.0"],
        ["--cors-origin", "https://a.example"],
        ["--cors-origin", "*"],
        ["--heartbeat-interval", "0"],
        ["--heartbeat-interval", "nan"],
        ["--heartbeat-interval", "inf"],
        ["--max-upstream-mib", "0"],
        ["--generate-api-key", "7"],
        ["--generate-api-key", "257"],
        ["--generate-api-key", "--allow-unauthenticated"],
        ["--api-key", "key", "--generate-api-key"],
        ["--api-key", "key", "--allow-unauthenticated"],
        ["--keystore", "--allow-unauthenticated"],
        ["--keystore", "--api-key", "key"],
        ["--keystore", "--generate-api-key"],
        ["--keystore-path", ""],
        ["--keystore-path", " "],
        ["--keystore-path", "k.db", "--api-key", "key"],
        ["--keystore-path", "k.db", "--generate-api-key"],
        ["--keystore-path", "k.db", "--allow-unauthenticated"],
        ["--api-key", " "],
    ],
)
def test_cli_rejects_unsafe_or_invalid_settings(cli_help, monkeypatch, options):
    monkeypatch.setattr("chat_bridge.__main__.uvicorn.run", no_server)
    monkeypatch.setattr(sys, "argv", ["chat-bridge", *options])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2


def run_cli(monkeypatch, *options):
    captured = []
    monkeypatch.setattr(
        "chat_bridge.__main__.create_app", lambda settings: captured.append(settings)
    )
    monkeypatch.setattr("chat_bridge.__main__.uvicorn.run", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["chat-bridge", *options])
    main()
    return captured[0]


@pytest.mark.parametrize(
    "length,groups", [(None, [4, 4, 4, 4]), ("8", [4, 4]), ("10", [4, 4, 2]), ("40", [4] * 10)]
)
def test_generate_api_key_prints_and_requires_a_one_time_key(
    cli_help, monkeypatch, capsys, length, groups
):
    # The optional LENGTH must not swallow the next option.
    options = ["--generate-api-key", *([length] if length else []), "--host", "0.0.0.0"]
    settings = run_cli(monkeypatch, *options)
    key = settings.api_key
    # The printed dashes are part of the key that clients send.
    assert [len(group) for group in key.split("-")] == groups
    assert set(key.replace("-", "")) <= set("abcdefghijklmnopqrstuvwxyz0123456789")
    assert capsys.readouterr().out == f"Bridge API key for this run: {key}\n"
    assert run_cli(monkeypatch, *options).api_key != key


def test_allow_unauthenticated_permits_open_exposure_only(cli_help, monkeypatch):
    settings = run_cli(
        monkeypatch, "--allow-unauthenticated", "--host", "0.0.0.0", "--cors-origin", "*"
    )
    assert settings.allow_unauthenticated and settings.api_key is None
    assert settings.cors_origins == ("*",)
    assert not settings.allow_remote_media_urls


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], "env-key"),
        (["--api-key", "cli-key"], "cli-key"),
        (["--generate-api-key"], "generated"),
        (["--allow-unauthenticated"], None),
    ],
)
def test_auth_options_override_environment_key(cli_help, monkeypatch, options, expected):
    monkeypatch.setenv("CHAT_BRIDGE_API_KEY", "env-key")
    # Each choice also satisfies the non-loopback requirement.
    settings = run_cli(monkeypatch, *options, "--host", "0.0.0.0")
    if expected == "generated":
        assert settings.api_key not in (None, "env-key") and "-" in settings.api_key
    else:
        assert settings.api_key == expected
    assert settings.allow_unauthenticated == (expected is None)


def test_keystore_cli_precedence(cli_help, monkeypatch, tmp_path):
    default = tmp_path / "chat-bridge" / "keys.db"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("CHAT_BRIDGE_API_KEY", "static-key")
    assert run_cli(monkeypatch, "--keystore").keystore == str(default)
    monkeypatch.setenv("CHAT_BRIDGE_KEYSTORE", "env.db")
    settings = run_cli(monkeypatch, "--host", "0.0.0.0", "--cors-origin", "*")
    assert settings.keystore == "env.db" and settings.api_key is None
    assert run_cli(monkeypatch, "--keystore").keystore == "env.db"
    # A path alone selects managed keys; naming the flag as well asks for the same store.
    assert run_cli(monkeypatch, "--keystore-path", "cli.db").keystore == "cli.db"
    assert run_cli(monkeypatch, "--keystore", "--keystore-path", "cli.db").keystore == "cli.db"
    static = run_cli(monkeypatch, "--api-key", "explicit")
    assert static.api_key == "explicit" and static.keystore is None
    opened = run_cli(monkeypatch, "--allow-unauthenticated")
    assert opened.allow_unauthenticated and opened.keystore is None


def test_generated_key_is_not_printed_when_settings_are_invalid(cli_help, monkeypatch, capsys):
    monkeypatch.setattr("chat_bridge.__main__.uvicorn.run", no_server)
    monkeypatch.setattr(
        sys, "argv", ["chat-bridge", "--generate-api-key", "--heartbeat-interval", "0"]
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert not capsys.readouterr().out
