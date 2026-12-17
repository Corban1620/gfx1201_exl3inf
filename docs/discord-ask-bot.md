---
description: Contract and verified behavior of the Discord /ask bot backed by the local Qwen4 TabbyAPI server.
read_if: Working on the Discord bot, its /ask output format, API wiring, credentials or launch.
---

# Discord `/ask` bot for Qwen4

## Contract

- Gateway bot (`discord.py` 2.7.1 in `discord-bot-venv/`, Python 3.12) with two global slash commands:
  - `/ask question:<text> [effort:low|high|xhigh|off]` — the requested flow.
  - `/status` — ephemeral check that the local server is reachable and which models/effort it uses.
- `/ask` behavior, in order (user chose a **single combined message** layout on 2026-12-14):
  1. `interaction.response.defer(thinking=True)` acknowledges within Discord's 3 s window.
  2. A followup message with literal `thinking...` is posted.
  3. That message is edited into one combined message: spoiler reasoning (`||...||`), blank line, answer, blank line, stats footer. No separate answer message for normal responses.
  4. Only if the combined content exceeds Discord's 2000-char cap does it spill into continuation followup messages, with spoiler pieces kept intact.
- If the model emits no reasoning (`effort=off`), the message is answer + footer with no spoiler block.
- Footer format: `qwen4-35b-a3b · 113 tok/s · 26 tok · ctx 3.5k/32.8k` — speed/tokens from `usage.completion_tokens_per_sec` / `completion_tokens` (fallback `timings.predicted_per_second` / `predicted_n`), prompt tokens from `usage.prompt_tokens`, context ceiling from the server's `/v1/models` `n_ctx` (fallback `QWEN_CONTEXT_SIZE`, default 32768). Short label from `QWEN_STATS_NAME`.

## API wiring

- Endpoint: `QWEN_API_BASE` default `http://127.0.0.1:5000/v1` (TabbyAPI OAI, bound 127.0.0.1 only).
- Request: `POST /chat/completions`, `stream: false`, `reasoning_effort` forwarded to the chat template, `max_tokens` from config.
- Response: reasoning is read from `reasoning_content` (TabbyAPI `reasoning: true` splits `<think>/</think>` out of `content`). Fallbacks: `reasoning`, `thinking`, or an inline `<think>...</think>` in `content`.
- `qwen4-effort-aliases.jinja` maps OpenAI names: medium→high, max→xhigh, minimal→low, none→off. Supported template efforts are `xhigh`, `high`, `low`, `off`.

## Credentials and config

- Discord credentials live in `discord_bot/.env` (mode 600): `DISCORD_TOKEN`, `DISCORD_APPLICATION_ID`, `DISCORD_PUBLIC_KEY`. Only the token is needed for a gateway bot; the other two are stored for reference.
- TabbyAPI key is read at runtime from `QWEN_API_KEY_PATH` (default `~/.config/opencode/secrets/tabby-api-key`), sent as `Authorization: Bearer ...`; `QWEN_API_KEY` can override it. Never log the key.
- Other env vars: `QWEN_MODEL`, `QWEN_STATS_NAME` (default `qwen4-35b-a3b`), `QWEN_CONTEXT_SIZE` (default 32768, overridden by server `n_ctx`), `QWEN_REASONING_EFFORT` (default `high`), `QWEN_MAX_TOKENS` (8192), `QWEN_TIMEOUT` (900 s), `DISCORD_GUILD_ID` (optional, instant guild-only sync), `DISCORD_BOT_ENV`.

## DMs and public access

- Slash commands are global with `dm_permission=True`, so the bot works in DMs as long as `DISCORD_GUILD_ID` is unset (guild-only commands would not appear in DMs).
- `Public Bot` was enabled by the user in the Developer Portal on 2026-12-14 and verified via `GET /applications/{id}` → `bot_public: True`. `PATCH /applications/{id}` and `PATCH /applications/@me` with the **bot token** return 200 but silently ignore `bot_public`; it must be toggled in the Developer Portal or with an owner user token. Do not claim this was enabled via API.
- The registered app is named `Tensix.` (bot username `Tensix`), not `Vulkan` — the screenshot with `Vulkan` came from a different application. Renaming also requires the Developer Portal; bot tokens cannot change the name.

## Launch

- `scripts/run-discord-bot.sh` — bot only; expects the server to be up.
- `scripts/start-qwen-discord.sh` — checks `/v1/models`, starts `run-tabby.sh` with `TABBY_CONFIG` if needed (wares up to 10 min, log `logs/tabby-discord.log`), then execs the bot.

## Verified (2026-12-14)

- `discord.py` 2.7.1 installed in `discord-bot-venv/`; PyPI reachable; pip cache/temp kept on the external drive.
- Real gateway login succeeded as `Tensix#0887` (ID 1581679721341526028) and `/ask` + `/status` were registered globally via `CommandTree.sync()`.
- The bot was in **0 guilds** at that time, so it must be invited before commands are usable: `https://discord.com/oauth2/authorize?client_id=1581679721341526028&scope=bot%20applications.commands&permissions=3072` (view channel + send messages).
- Mock HTTP smoke test passed: Bearer auth, `/v1/models`, and reasoning/answer field parsing.
- Simulated interaction test passed: placeholder edited into one combined spoiler+answer+footer message; long output continues in extra messages, all <= 2000 chars. Footer matches the requested format exactly in a mock response.
- Not yet verified end-to-end with a live model response or a real guild `/ask`; do not claim full runtime success until that is done.
