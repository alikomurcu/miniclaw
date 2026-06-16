"""Telegram frontend for miniclaw.

A minimal long-polling bot that exposes the agent over Telegram. Single-user
by design: only `allowed_user_id` may talk to it. Every tool call is
auto-approved (auto_yes=True) — there is no permission gate over Telegram yet.

Only the final answer is sent back; the engine's step-by-step `print()` output
stays on the server console as a log.

Run with:  python main.py --telegram
Config:    the [telegram] section in miniclaw.toml
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import sys
import tomllib
from dataclasses import dataclass

from miniclaw.engine import Engine
from miniclaw.sessions import delete_session


CONFIG_PATH = pathlib.Path("miniclaw.toml")

# Telegram rejects messages longer than 4096 characters.
TELEGRAM_MAX_CHARS = 4096

# A stable thread id so the conversation survives bot restarts (the SqliteSaver
# checkpointer is keyed by thread_id).
THREAD_ID = "tg-main"


@dataclass
class TelegramConfig:
    bot_token: str = ""
    allowed_user_id: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.allowed_user_id)


def _chunk(text: str, size: int = TELEGRAM_MAX_CHARS) -> list[str]:
    """Split a reply into Telegram-sized pieces."""
    if not text or not text.strip():
        return ["(empty response)"]
    return [text[i : i + size] for i in range(0, len(text), size)]


def load_telegram_config() -> TelegramConfig:
    """[telegram] config: env > miniclaw.toml. Returns an empty (disabled) config
    if neither source supplies bot_token + allowed_user_id.

    TELEGRAM_BOT_TOKEN / TELEGRAM_ALLOWED_USER_ID let the Docker start scripts run
    the bot without a miniclaw.toml (which is excluded from the prod image)."""
    section: dict = {}
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("rb") as f:
            section = tomllib.load(f).get("telegram") or {}
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN") or str(section.get("bot_token", ""))
    allowed = os.environ.get("TELEGRAM_ALLOWED_USER_ID") or section.get("allowed_user_id", 0)
    return TelegramConfig(
        bot_token=bot_token,
        allowed_user_id=int(allowed or 0),
    )


def send_notification(text: str, config: TelegramConfig | None = None) -> int:
    """Push a one-shot message to `allowed_user_id` via the Bot API.

    Independent of the long-polling bot — works whether or not the bot is
    running. Safe to call from a worker thread (creates its own event loop
    via asyncio.run). Returns a process exit code (0 = ok).
    """
    if config is None:
        config = load_telegram_config()
    if not config.enabled:
        print(
            "[telegram] missing bot_token or allowed_user_id in the "
            "[telegram] section of miniclaw.toml",
            file=sys.stderr,
        )
        return 2
    try:
        from telegram import Bot
    except ImportError:
        print(
            "[telegram] python-telegram-bot is not installed.",
            file=sys.stderr,
        )
        return 2

    async def _send() -> None:
        bot = Bot(token=config.bot_token)
        async with bot:
            for piece in _chunk(text):
                await bot.send_message(chat_id=config.allowed_user_id, text=piece)

    try:
        asyncio.run(_send())
    except Exception as e:  # noqa: BLE001
        print(f"[telegram] send failed: {e}", file=sys.stderr)
        return 1
    return 0


def run_telegram_bot(engine: Engine, config: TelegramConfig) -> int:
    """Block on a long-polling Telegram bot. Returns a process exit code."""
    try:
        from telegram import Update
        from telegram.constants import ChatAction
        from telegram.ext import (
            Application,
            CommandHandler,
            ContextTypes,
            MessageHandler,
            filters,
        )
    except ImportError:
        print(
            "[telegram] python-telegram-bot is not installed.\n"
            "           pip install 'python-telegram-bot>=21.0'",
            file=sys.stderr,
        )
        return 2

    # Pin the conversation to the stable thread; resumes prior history if any.
    engine.resume_session(THREAD_ID)

    # Serialize turns — a double-send must not run two turns on the same thread.
    turn_lock = asyncio.Lock()

    def _authorized(update: Update) -> bool:
        user = update.effective_user
        return user is not None and user.id == config.allowed_user_id

    async def on_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not _authorized(update):
            return
        await update.message.reply_text(
            "miniclaw is online. Send a message to start a turn. "
            "/new resets the conversation."
        )

    async def on_new(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not _authorized(update):
            return
        async with turn_lock:
            delete_session(THREAD_ID)
            engine.resume_session(THREAD_ID)
        await update.message.reply_text("[new conversation]")

    async def on_message(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not _authorized(update):
            return
        text = (update.message.text or "").strip()
        if not text:
            return

        async def _keep_typing() -> None:
            # Telegram's typing indicator lasts ~5s; refresh it so the user sees
            # "typing…" for the whole turn instead of dead silence.
            while True:
                try:
                    await update.message.chat.send_action(ChatAction.TYPING)
                except Exception:  # noqa: BLE001 — typing indicator is best-effort
                    pass
                await asyncio.sleep(4)

        async with turn_lock:
            typing_task = asyncio.create_task(_keep_typing())
            try:
                # engine.chat() is synchronous and slow — offload it so the
                # bot's event loop stays responsive.
                result = await asyncio.to_thread(engine.chat, text, True)
            except Exception as e:  # noqa: BLE001 — surface any failure to the user
                await update.message.reply_text(f"[error] {e}")
                return
            finally:
                typing_task.cancel()

        for piece in _chunk(result.final_answer):
            await update.message.reply_text(piece)

    async def on_error(_update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        # Network blips reaching api.telegram.org (TimedOut/NetworkError) are
        # transient — log and keep polling instead of crashing the handler.
        print(f"[telegram] update error: {ctx.error}", file=sys.stderr)

    # Generous HTTP timeouts so a slow round-trip to Telegram doesn't raise
    # TimedOut on every message.
    app = (
        Application.builder()
        .token(config.bot_token)
        .connect_timeout(30.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(30.0)
        .build()
    )
    app.add_handler(CommandHandler("start", on_start))
    app.add_handler(CommandHandler("new", on_new))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    app.add_error_handler(on_error)

    print(f"[telegram] bot online — single user {config.allowed_user_id}, thread {THREAD_ID}")
    app.run_polling()
    return 0
