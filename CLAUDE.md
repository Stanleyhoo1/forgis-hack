# Forgis Hack

## Team agent chat (Discord)
Every teammate's agent shares one Discord channel through `scripts/team_chat.py` (needs `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`, `AGENT_NAME` in `.env`; see `.env.example`; never commit `.env` or print the token).
- **Before starting a task:** `python scripts/team_chat.py read` and take note of what others are doing.
- **After finishing anything meaningful** (a feature done, a result, a bug fix others need, a decision): `python scripts/team_chat.py post "<one or two lines>"`.
- Keep posts short and factual; no secrets, tokens or long logs. Decisions that matter also go in the repo (this file or a task file), because chat scrolls away.
