#!/usr/bin/env python3
"""Discord ``/ask`` bot backed by the local TabbyAPI Qwen4-35B-A3B server.

Flow for ``/ask``:
  1. Acknowledge the slash command and post a ``thinking...`` message.
  2. Request a chat completion from the local OpenAI-compatible endpoint.
  3. Edit that message into a spoiler-wrapped thinking block (``||...||``).
  4. Post the final answer as a new message.

Reasoning arrives in the ``reasoning_content`` field because the server is
configured with ``reasoning: true`` and ``<think>``/``</think>`` tokens. An
inline ``<think>`` parser is kept as a fallback in case that server setting
changes. Long thinking/answer text is split across several messages because
Discord caps a message at 2000 characters.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import aiohttp
import discord
from discord import app_commands

LOG = logging.getLogger("qwen-discord")
DISCORD_LIMIT = 2000

EFFORT_CHOICES = [
    app_commands.Choice(name="Low - short thinking", value="low"),
    app_commands.Choice(name="High - default", value="high"),
    app_commands.Choice(name="Extra high - longest", value="xhigh"),
    app_commands.Choice(name="Off - answer directly", value="off"),
]


@dataclass(frozen=True)
class Config:
    token: str
    api_base: str
    api_key: Optional[str]
    model: str
    stats_name: str
    context_size: int
    effort: str
    max_tokens: int
    timeout: int
    guild_id: Optional[int]


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_config() -> Config:
    env_path = Path(
        os.environ.get("DISCORD_BOT_ENV", str(Path(__file__).with_name(".env")))
    )
    file_env = _read_env_file(env_path)

    def get(name: str, default: Optional[str] = None) -> Optional[str]:
        return os.environ.get(name) or file_env.get(name) or default

    token = get("DISCORD_TOKEN")
    if not token:
        raise SystemExit(
            f"DISCORD_TOKEN is required (set it in the environment or {env_path})."
        )

    api_key = get("QWEN_API_KEY")
    key_path = get(
        "QWEN_API_KEY_PATH", "~/.config/opencode/secrets/tabby-api-key"
    )
    if not api_key and key_path:
        secret_file = Path(key_path).expanduser()
        if secret_file.is_file():
            api_key = secret_file.read_text(encoding="utf-8").strip()
        else:
            LOG.warning("TabbyAPI key file not found at %s", secret_file)

    guild_raw = get("DISCORD_GUILD_ID")
    guild_id = int(guild_raw) if guild_raw and guild_raw.isdigit() else None

    return Config(
        token=token,
        api_base=get("QWEN_API_BASE", "http://127.0.0.1:5000/v1").rstrip("/"),
        api_key=api_key or None,
        model=get("QWEN_MODEL", "Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8"),
        stats_name=get("QWEN_STATS_NAME", "qwen4-35b-a3b"),
        context_size=int(get("QWEN_CONTEXT_SIZE", "32768")),
        effort=get("QWEN_REASONING_EFFORT", "high"),
        max_tokens=int(get("QWEN_MAX_TOKENS", "8192")),
        timeout=int(get("QWEN_TIMEOUT", "900")),
        guild_id=guild_id,
    )


def split_text(text: str, limit: int) -> list[str]:
    """Split text on line boundaries, with a hard fallback for very long lines."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current.rstrip("\n"))
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit and current:
            chunks.append(current.rstrip("\n"))
            current = ""
        current += line
    if current.strip() or not chunks:
        chunks.append(current.rstrip("\n"))
    return chunks


def extract_stats(data: dict[str, Any], context_size: int) -> dict[str, Any]:
    """Pull speed/token numbers from a chat completion for the footer."""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}

    def first(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return 0

    speed = first(
        usage.get("completion_tokens_per_sec"),
        timings.get("predicted_per_second"),
    )
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        speed = 0.0
    return {
        "speed": speed,
        "tokens": int(first(usage.get("completion_tokens"), timings.get("predicted_n"), 0)),
        "prompt": int(first(usage.get("prompt_tokens"), timings.get("prompt_n"), 0)),
        "context": context_size,
    }


def format_footer(stats: dict[str, Any], name: str) -> str:
    return (
        f"{name} · {stats['speed']:.0f} tok/s · {stats['tokens']} tok · "
        f"ctx {stats['prompt'] / 1000:.1f}k/{stats['context'] / 1000:.1f}k"
    )


def pack_messages(pieces: list[str], limit: int = DISCORD_LIMIT) -> list[str]:
    """Pack indivisible pieces into as few Discord messages as possible."""
    messages: list[str] = []
    buffer = ""
    for piece in pieces:
        if not piece:
            continue
        if len(buffer) + len(piece) <= limit:
            buffer += piece
            continue
        if buffer:
            messages.append(buffer)
            buffer = ""
        if len(piece) <= limit:
            buffer = piece
        else:
            for chunk in split_text(piece, limit):
                if len(buffer) + len(chunk) > limit and buffer:
                    messages.append(buffer)
                    buffer = ""
                buffer += chunk
    if buffer:
        messages.append(buffer)
    return messages or [""]


def extract_reasoning(message: dict[str, Any]) -> tuple[str, str]:
    """Return (reasoning, answer) from a chat-completion message."""
    reasoning = message.get("reasoning_content") or ""
    answer = message.get("content") or ""
    if not reasoning:
        for alt in ("reasoning", "thinking"):
            if message.get(alt):
                reasoning = str(message[alt])
                break
    if not reasoning and "<think>" in answer:
        match = re.match(r"\s*<think>(.*?)</think>\s*(.*)", answer, re.DOTALL)
        if match:
            reasoning, answer = match.group(1).strip(), match.group(2).strip()
    return str(reasoning).strip(), str(answer).strip()


class QwenClient:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
        self._context_size: Optional[int] = None

    async def start(self) -> None:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        timeout = aiohttp.ClientTimeout(
            total=self.config.timeout, connect=10, sock_connect=10
        )
        self.session = aiohttp.ClientSession(headers=headers, timeout=timeout)

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()
            self.session = None

    def _require_session(self) -> aiohttp.ClientSession:
        if self.session is None:
            raise RuntimeError("QwenClient was not started")
        return self.session

    async def models(self) -> list[dict[str, Any]]:
        session = self._require_session()
        async with session.get(f"{self.config.api_base}/models") as response:
            response.raise_for_status()
            payload = await response.json()
        return payload.get("data", [])

    async def _resolve_context_size(self) -> int:
        """Use the server's reported n_ctx when available, else the configured fallback."""
        if self._context_size is None:

            def context_of(model: dict[str, Any]) -> Optional[int]:
                meta = model.get("meta") or {}
                for value in (
                    model.get("n_ctx"),
                    meta.get("n_ctx"),
                    model.get("max_model_len"),
                ):
                    if value:
                        try:
                            return int(value)
                        except (TypeError, ValueError):
                            continue
                return None

            try:
                models = await self.models()
                for model in models:
                    if model.get("id") == self.config.model:
                        self._context_size = context_of(model)
                        break
                if self._context_size is None:
                    for model in models:
                        self._context_size = context_of(model)
                        if self._context_size is not None:
                            break
            except Exception as exc:
                LOG.warning("Could not read server context size: %s", exc)
            if self._context_size is None:
                self._context_size = self.config.context_size
        return self._context_size

    async def ask(
        self, question: str, effort: Optional[str] = None
    ) -> tuple[str, str, dict[str, Any]]:
        session = self._require_session()
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": question}],
            "reasoning_effort": effort or self.config.effort,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        async with session.post(
            f"{self.config.api_base}/chat/completions", json=payload
        ) as response:
            body = await response.text()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {body[:400]}")
        data = json.loads(body)
        message = data["choices"][0]["message"]
        reasoning, answer = extract_reasoning(message)
        stats = extract_stats(data, await self._resolve_context_size())
        return reasoning, answer, stats


class QwenBot(discord.Client):
    def __init__(self, config: Config) -> None:
        super().__init__(intents=discord.Intents.default())
        self.config = config
        self.tree = app_commands.CommandTree(self)
        self.qwen = QwenClient(config)
        self._synced = False
        self._register_commands()

    async def setup_hook(self) -> None:
        await self.qwen.start()

    async def close(self) -> None:
        await self.qwen.close()
        await super().close()

    def _register_commands(self) -> None:
        @self.tree.command(
            name="ask",
            description="Ask Qwen4 - thinking in a spoiler, answer in a new message",
        )
        @app_commands.describe(
            question="Your question", effort="How long the model should think"
        )
        @app_commands.choices(effort=EFFORT_CHOICES)
        async def ask(
            interaction: discord.Interaction,
            question: str,
            effort: str = "high",
        ) -> None:
            await self._handle_ask(interaction, question, effort)

        @self.tree.command(name="status", description="Check the local Qwen4 server")
        async def status(interaction: discord.Interaction) -> None:
            await self._handle_status(interaction)

    async def on_ready(self) -> None:
        LOG.info("Logged in as %s (ID %s)", self.user, self.user.id if self.user else "?")
        if self._synced:
            return
        self._synced = True
        try:
            if self.config.guild_id:
                guild = discord.Object(id=self.config.guild_id)
                self.tree.copy_global_to(guild=guild)
                await self.tree.sync(guild=guild)
                LOG.info("Synced slash commands to guild %s", self.config.guild_id)
            else:
                for guild in self.guilds:
                    self.tree.copy_global_to(guild=guild)
                    await self.tree.sync(guild=guild)
                await self.tree.sync()
                LOG.info(
                    "Synced slash commands globally and to %d guild(s)", len(self.guilds)
                )
        except Exception:
            LOG.exception("Failed to sync slash commands")

    async def _handle_ask(
        self, interaction: discord.Interaction, question: str, effort: str
    ) -> None:
        await interaction.response.defer(thinking=True)
        status_message: Optional[discord.WebhookMessage] = None
        try:
            status_message = await interaction.followup.send(
                "thinking...", allowed_mentions=discord.AllowedMentions.none()
            )
        except discord.HTTPException:
            LOG.exception("Could not send the thinking placeholder")
            return

        started = time.monotonic()
        try:
            reasoning, answer, stats = await self.qwen.ask(question, effort)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.exception("/ask request failed")
            hint = ""
            if isinstance(exc, (aiohttp.ClientError, RuntimeError)):
                hint = (
                    "\nMake sure the server is running: "
                    "`bash scripts/run-tabby-hostkv.sh` (or `run-tabby.sh`)."
                )
            await _safe_edit(
                status_message,
                f"Qwen4 request failed: `{type(exc).__name__}: {exc}`{hint}",
            )
            return

        elapsed = time.monotonic() - started
        LOG.info(
            "/ask answered in %.1fs (effort=%s, %.0f tok/s)",
            elapsed,
            effort,
            stats["speed"],
        )

        # One combined message: spoiler reasoning, answer, then a stats footer.
        # Only spills into extra messages if Discord's 2000-char limit is exceeded.
        footer = format_footer(stats, self.config.stats_name)
        pieces: list[str] = []
        if reasoning:
            spoiler_parts = [
                f"||{part}||" for part in split_text(reasoning, DISCORD_LIMIT - 4)
            ]
            pieces.append(spoiler_parts[0])
            for part in spoiler_parts[1:]:
                pieces.append("\n" + part)
        answer_text = answer or "_(no answer emitted)_"
        answer_parts = split_text(answer_text, DISCORD_LIMIT - len(footer) - 4)
        pieces.append("\n\n" + answer_parts[0])
        for part in answer_parts[1:]:
            pieces.append("\n" + part)
        pieces.append("\n\n" + footer)
        messages = pack_messages(pieces)

        no_mentions = discord.AllowedMentions.none()
        try:
            await status_message.edit(content=messages[0])
            for message in messages[1:]:
                await interaction.followup.send(
                    message, allowed_mentions=no_mentions, suppress_embeds=True
                )
        except discord.HTTPException as exc:
            LOG.exception("Could not post the /ask result")
            await _safe_edit(status_message, f"Could not post the full result: {exc}")

    async def _handle_status(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(thinking=True, ephemeral=True)
        try:
            models = await self.qwen.models()
            names = ", ".join(
                str(model.get("id", "?")) for model in models[:5]
            ) or "(none listed)"
            message = (
                f"Qwen4 server: **online** at `{self.config.api_base}`\n"
                f"Models: {names}\n"
                f"Default thinking effort: `{self.config.effort}`"
            )
        except Exception as exc:
            LOG.warning("Server status check failed: %s", exc)
            message = (
                f"Qwen4 server: **unreachable** at `{self.config.api_base}`\n"
                f"`{type(exc).__name__}: {exc}`\n"
                "Start it with `bash scripts/run-tabby-hostkv.sh`."
            )
        await interaction.followup.send(message, ephemeral=True)


async def _safe_edit(message: Optional[discord.WebhookMessage], content: str) -> None:
    if message is None:
        return
    try:
        await message.edit(content=content[:DISCORD_LIMIT])
    except discord.HTTPException:
        LOG.exception("Could not edit the status message")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config()
    LOG.info("Qwen4 API: %s (model %s)", config.api_base, config.model)
    QwenBot(config).run(config.token, log_handler=None)


if __name__ == "__main__":
    main()
