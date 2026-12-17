# Running the Qwen4 Discord bot

Setup/contract: `specs/discord-ask-bot.md`.

## One-time setup

- venv: `discord-bot-venv/` (Python 3.12, discord.py 2.7.1 + aiohttp). Recreate with:
  `TMPDIR=$PWD/pip-tmp PIP_CACHE_DIR=$PWD/pip-cache python3.12 -m venv discord-bot-venv`
  then `discord-bot-venv/bin/pip install discord.py`.
- Credentials: `discord_bot/.env` (mode 600). Edit it only to rotate the token or change the API address; the TabbyAPI key is read from `~/.config/opencode/secrets/tabby-api-key` unless `QWEN_API_KEY` is set.
- Invite the bot to a server (it had 0 guilds on 2026-12-14):
  `https://discord.com/oauth2/authorize?client_id=1581679721341526028&scope=bot%20applications.commands&permissions=3072`
- Global commands can take up to an hour to appear. To make `/ask` appear immediately in one server, set `DISCORD_GUILD_ID=<id>` in `discord_bot/.env`; the bot syncs guild commands to that server on startup.

## Running state (2026-12-14)

- Server and bot run as **separate** background tasks: `TABBY_CONFIG=$PWD/tabby-config.yml bash scripts/run-tabby.sh` → `logs/tabby-discord.log` (shell `sh_27200a732001IvoLI67kWetFV1`), and `bash scripts/run-discord-bot.sh` → `logs/discord-bot-run.log` (shell `sh_27200f3be001p37cJjiv0E2z96`). This way restarting the bot does not kill the server.
- On 2026-12-14 the user had the **bot only** killed (PID 3748381); the server stayed up on 127.0.0.1:5000. Restart the bot with `bash scripts/run-discord-bot.sh` when needed.
- Verified: API on 127.0.0.1:5000 with model `Qwen4-35B-A3B-exl3-4.17bpw_h5_ng8`, `n_ctx` 261888; real chat completion returned content + separate `reasoning_content` at ~40-53 tok/s; bot logged in as `Tensix#0887` and synced globally plus 1 guild.
- Footer context denominator reads the server's `meta.n_ctx` (261888 → `261.9k`); top-level `n_ctx` does not exist in TabbyAPI's `/v1/models` response. Public Bot verified ON.
- Bug fixed 2026-12-14: `WebhookMessage.edit()` does not accept `suppress_embeds`, which crashed `/ask` after generation and left `thinking...` stuck. The edit now passes only `content`; only `followup.send()` uses `suppress_embeds`. The strict fake-message smoke test in `.tmp_probe/test_ask_flow.py` guards this.
- `scripts/start-qwen-discord.sh` still launches both in one process group; killing the bot from that stack also kills the server. Prefer the two separate launchers above for live operation.

## Run

- Server already running: `bash scripts/run-discord-bot.sh`
- Start server if needed, then bot: `bash scripts/start-qwen-discord.sh` (uses `TABBY_CONFIG`, default `tabby-config.yml`; waits for `/v1/models`; server log `logs/tabby-discord.log`).
- Keep both bound to 127.0.0.1. Do not expose the API without a key.

## Usage and troubleshooting

- `/ask question:"..." effort:high` → `thinking...` → that message becomes one combined `||reasoning||` + answer + `qwen4-35b-a3b · 113 tok/s · 26 tok · ctx 3.5k/32.8k` footer. `effort` accepts low/high/xhigh/off. Very long output spills into continuation messages at the 2000-char cap.
- In DMs: open a DM with **Tensix** and use `/ask`. Commands are global with DM permission, but keep `DISCORD_GUILD_ID` unset. Friends cannot DM it until **Public Bot** is enabled in Developer Portal → Application → Bot → Public Bot (bot-token PATCH is silently ignored).
- `/status` (ephemeral) reports whether the API is reachable, model IDs, and default effort. If it says unreachable, start the server with `bash scripts/run-tabby-hostkv.sh` or `run-tabby.sh`.
- Long reasoning/answers are split across multiple messages because of Discord's 2000-character cap.
- Startup log: `logs/discord-bot-startup.log` (or the terminal). Syntax/logic checks: `discord-bot-venv/bin/python -m py_compile discord_bot/qwen_bot.py`, and the mock tests in `.tmp_probe/test_qwen_bot.py` and `.tmp_probe/test_ask_flow.py`.
