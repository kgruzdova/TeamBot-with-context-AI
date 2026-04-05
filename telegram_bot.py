import logging
import os
import re
import sys
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import telebot
import telebot.apihelper as telebot_apihelper
from telebot.apihelper import ApiTelegramException
from telebot.types import BotCommand, BotCommandScopeAllGroupChats, BotCommandScopeAllPrivateChats, Message
from telebot.util import extract_arguments, extract_entity, split_string

from config import Settings, load_settings
from haystack_pipeline import IndexedMessage, TeamBotPipelines


logger = logging.getLogger("teambot")

# Как в примере UX: сначала короткий ответ-reply, затем тот же message_id правится на итог.
MSG_ANALYZING_CONTEXT = "🤔 Анализирую контекст и формирую ответ..."


def setup_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    log_file = os.getenv("LOG_FILE", "logs/teambot.log")

    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = Path(__file__).resolve().parent / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    stream_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)

    # Make third-party logs visible for diagnostics.
    logging.getLogger("telebot").setLevel(level)
    logging.getLogger("haystack").setLevel(level)
    logging.getLogger("haystack_integrations").setLevel(level)
    logging.getLogger("openai").setLevel(level)

    logger.info("Logging initialized: level=%s file=%s", level_name, log_path)


def setup_global_exception_logging() -> None:
    def handle_exception(exc_type, exc_value, exc_traceback) -> None:  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))

    def handle_thread_exception(args: threading.ExceptHookArgs) -> None:
        logger.critical(
            "Unhandled thread exception in %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = handle_exception
    threading.excepthook = handle_thread_exception


@dataclass
class ListeningSession:
    session_id: str
    started_at: datetime
    messages: list[IndexedMessage] = field(default_factory=list)


class TeamTelegramBot:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipelines = TeamBotPipelines(settings)
        self.bot = telebot.TeleBot(settings.telegram_bot_token, parse_mode=None)
        self.active_sessions: dict[int, ListeningSession] = {}
        self.bot_username = ""
        self.bot_user_id = 0
        # Доп. имя из .env, если нужно совпадать с тем, что пишут в чате (редкий кейс).
        self._expected_username = (os.getenv("TELEGRAM_BOT_USERNAME") or "").strip().lstrip("@").lower()
        self._recent_max = max(10, int(os.getenv("RECENT_MESSAGES_MAX", "80")))
        self.recent_by_chat: dict[int, deque[IndexedMessage]] = defaultdict(
            lambda: deque(maxlen=self._recent_max)
        )
        self._register_handlers()

    @staticmethod
    def _reply_thread_kwargs(message: Message) -> dict:
        mtid = getattr(message, "message_thread_id", None)
        return {"message_thread_id": mtid} if mtid is not None else {}

    def _reply_text(self, message: Message, text: str, *, as_reply: bool = True) -> None:
        """
        Ответ в чат с учётом топиков форума (message_thread_id) и лимита длины Telegram.
        Без thread_id ответ в теме форума часто не попадает в ту же ветку или не виден пользователю.
        """
        body = (text or "").strip() or "—"
        kwargs: dict = self._reply_thread_kwargs(message)

        chunks = split_string(body, 4000)
        for i, part in enumerate(chunks):
            try:
                if i == 0 and as_reply:
                    sent = self.bot.reply_to(message, part, **kwargs)
                else:
                    sent = self.bot.send_message(message.chat.id, part, **kwargs)
                logger.info(
                    "Telegram send OK chat_id=%s thread_id=%s part=%s/%s sent_message_id=%s",
                    message.chat.id,
                    kwargs.get("message_thread_id"),
                    i + 1,
                    len(chunks),
                    getattr(sent, "message_id", None),
                )
            except ApiTelegramException as exc:
                logger.error(
                    "Telegram API отклонила отправку: error_code=%s api_result=%r description=%s",
                    getattr(exc, "error_code", None),
                    getattr(exc, "result_json", None),
                    getattr(exc, "description", None) or str(exc),
                )
                raise

    def _send_analyzing_placeholder_reply(self, message: Message) -> Message | None:
        """Reply на сообщение-триггер с текстом ожидания (как в референс-скрине)."""
        try:
            sent = self.bot.reply_to(message, MSG_ANALYZING_CONTEXT, **self._reply_thread_kwargs(message))
            logger.info(
                "Telegram placeholder OK chat_id=%s thread_id=%s sent_message_id=%s",
                message.chat.id,
                getattr(message, "message_thread_id", None),
                getattr(sent, "message_id", None),
            )
            return sent
        except ApiTelegramException as exc:
            logger.error(
                "Не удалось отправить плейсхолдер «анализ»: error_code=%s description=%s",
                getattr(exc, "error_code", None),
                getattr(exc, "description", None) or str(exc),
            )
            return None

    def _publish_opinion_result(
        self,
        trigger_message: Message,
        placeholder: Message | None,
        answer: str,
    ) -> None:
        """Заменить плейсхолдер на итог через edit; если длинно или edit не удался — новый reply."""
        body = (answer or "").strip() or "—"
        chat_id = trigger_message.chat.id

        if placeholder is not None and len(body) <= 4096:
            try:
                self.bot.edit_message_text(
                    body,
                    chat_id=chat_id,
                    message_id=placeholder.message_id,
                )
                logger.info(
                    "Telegram edit OK (финальный ответ) chat_id=%s message_id=%s",
                    chat_id,
                    placeholder.message_id,
                )
                return
            except ApiTelegramException as exc:
                logger.warning(
                    "edit_message_text не удался, шлём новым сообщением: %s",
                    getattr(exc, "description", None) or exc,
                )
            except Exception:
                logger.exception("edit_message_text unexpected error")

        if placeholder is not None:
            try:
                self.bot.delete_message(chat_id, placeholder.message_id)
            except Exception:
                logger.debug("delete placeholder failed", exc_info=True)

        self._reply_text(trigger_message, body)

    def _handle_opinion_pipeline_error(
        self,
        trigger_message: Message,
        placeholder: Message | None,
        err: str,
    ) -> None:
        short = f"⚠️ {err}"[:4096]
        if placeholder is not None:
            try:
                self.bot.edit_message_text(
                    short,
                    chat_id=trigger_message.chat.id,
                    message_id=placeholder.message_id,
                )
                return
            except Exception:
                logger.debug("edit placeholder with error failed", exc_info=True)
            try:
                self.bot.delete_message(trigger_message.chat.id, placeholder.message_id)
            except Exception:
                pass
        self._reply_text(trigger_message, short)

    def _run_opinion_flow(self, message: Message, chat_id: int, question: str, recent_block: str) -> None:
        placeholder = self._send_analyzing_placeholder_reply(message)
        try:
            mtid = getattr(message, "message_thread_id", None)
            if mtid is not None:
                self.bot.send_chat_action(chat_id, "typing", message_thread_id=mtid)
            else:
                self.bot.send_chat_action(chat_id, "typing")
        except Exception:
            logger.debug("send_chat_action failed", exc_info=True)

        try:
            answer = self.pipelines.answer_opinion_multistep(
                chat_id=chat_id,
                question=question,
                recent_messages=recent_block,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Opinion multistep (LLM/RAG) failed")
            self._handle_opinion_pipeline_error(message, placeholder, str(exc))
            return

        try:
            self._publish_opinion_result(message, placeholder, answer)
        except ApiTelegramException:
            logger.exception("Telegram send after successful opinion pipeline")
            raise

    def _setup_command_menu(self) -> None:
        """
        Подсказки при вводе «/» в Telegram (setMyCommands).
        Для групп и личных чатов задаём отдельные наборы — так удобнее в супергруппах.
        """
        group_cmds = [
            BotCommand("start_listening", "Начать запись сообщений в память (до stop_listening)"),
            BotCommand("stop_listening", "Остановить запись и получить резюме сессии"),
            BotCommand("listen_start", "Алиас: то же, что start_listening"),
            BotCommand("listen_stop", "Алиас: то же, что stop_listening"),
            BotCommand("ask", "Вопрос по контексту чата: /ask ваш вопрос"),
        ]
        private_cmds = [
            BotCommand("start_listening", "Начать режим слушания (как в группе)"),
            BotCommand("stop_listening", "Остановить и получить резюме"),
            BotCommand("ask", "Вопрос: /ask текст"),
        ]
        try:
            self.bot.set_my_commands(group_cmds, scope=BotCommandScopeAllGroupChats())
            self.bot.set_my_commands(private_cmds, scope=BotCommandScopeAllPrivateChats())
            logger.info("Меню команд Telegram (подсказки при /) обновлено для групп и личных чатов.")
        except ApiTelegramException as exc:
            logger.warning(
                "Не удалось set_my_commands: %s — подсказки можно задать вручную в @BotFather (/setcommands).",
                getattr(exc, "description", None) or exc,
            )
        except Exception:
            logger.exception("Не удалось обновить меню команд бота")

    def start(self) -> None:
        logger.info("Bot process starting...")
        read_to = int(os.getenv("TELEGRAM_HTTP_READ_TIMEOUT", "90"))
        conn_to = int(os.getenv("TELEGRAM_HTTP_CONNECT_TIMEOUT", "15"))
        telebot_apihelper.READ_TIMEOUT = read_to
        telebot_apihelper.CONNECT_TIMEOUT = conn_to

        me = self.bot.get_me()
        self.bot_username = me.username or ""
        self.bot_user_id = me.id
        logger.info("Bot username: @%s id=%s", self.bot_username, self.bot_user_id)
        logger.info(
            "Контекст чата как в группе с примером: в @BotFather отключите «Group Privacy», "
            "иначе бот не видит чужие сообщения и буфер недавних реплик будет неполным."
        )
        if self._expected_username and self._expected_username != (self.bot_username or "").lower():
            logger.warning(
                "TELEGRAM_BOT_USERNAME=%s не совпадает с get_me() @%s — упоминания проверяются по обоим.",
                self._expected_username,
                self.bot_username,
            )

        try:
            wh = self.bot.get_webhook_info()
            url = getattr(wh, "url", None) or ""
            logger.info("Telegram webhook: url=%r pending=%s", url, getattr(wh, "pending_update_count", None))
            if url:
                logger.warning("Снят webhook (иначе long polling не получает сообщения).")
                self.bot.remove_webhook()
        except Exception:
            logger.exception("Не удалось проверить/снять webhook")

        self._setup_command_menu()

        lp = max(1, min(int(os.getenv("TELEGRAM_LONG_POLLING_TIMEOUT", "50")), 50))
        logger.info("Starting long polling (long_polling_timeout=%ss, HTTP read>=%ss)...", lp, read_to)
        self.bot.infinity_polling(
            skip_pending=True,
            timeout=0,
            long_polling_timeout=lp,
        )

    def _register_handlers(self) -> None:
        @self.bot.message_handler(commands=["listen_start", "start_listening", "start"])
        def start_listening(message: Message) -> None:
            self._start_listening(message)

        @self.bot.message_handler(commands=["listen_stop", "stop_listening", "stop"])
        def stop_listening(message: Message) -> None:
            self._stop_listening(message)

        @self.bot.message_handler(commands=["ask"])
        def handle_ask(message: Message) -> None:
            self._handle_ask_command(message)

        @self.bot.message_handler(content_types=["text"])
        def on_text(message: Message) -> None:
            self._handle_text(message)

    def _start_listening(self, message: Message) -> None:
        chat_id = message.chat.id
        chat_name = message.chat.title or message.chat.username or str(chat_id)
        logger.info("Command /listen_start in chat_id=%s", chat_id)

        if chat_id in self.active_sessions:
            session = self.active_sessions[chat_id]
            self._reply_text(message, f"Слушание уже активно.\nSession ID: {session.session_id}")
            return

        session = ListeningSession(
            session_id=str(uuid4())[:8],
            started_at=datetime.now(timezone.utc),
        )
        self.active_sessions[chat_id] = session

        self._reply_text(
            message,
            (
                f"Начал слушать чат '{chat_name}'.\n"
                f"Session ID: {session.session_id}\n"
                "Буду индексировать новые сообщения до /listen_stop."
            ),
        )

    def _stop_listening(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Command /listen_stop in chat_id=%s", chat_id)
        session = self.active_sessions.pop(chat_id, None)
        if session is None:
            self._reply_text(message, "Слушание не активно. Сначала вызовите /listen_start.")
            return

        if not session.messages:
            self._reply_text(message, "Сессия остановлена, но новых текстовых сообщений не было.")
            return

        started = session.started_at.astimezone(timezone.utc)
        ended = datetime.now(timezone.utc)
        period = f"{started.isoformat()} - {ended.isoformat()}"
        transcript = self._build_transcript(session.messages)
        chat_name = message.chat.title or message.chat.username or str(chat_id)

        try:
            summary_text = self.pipelines.summarize_session(
                chat_name=chat_name,
                session_id=session.session_id,
                transcript=transcript,
                period=period,
            )
            summary_doc = IndexedMessage(
                chat_id=chat_id,
                chat_name=chat_name,
                session_id=session.session_id,
                message_id=int(f"{ended.timestamp():.0f}"),
                user_id=self.bot_user_id,
                author_name=self.bot_username or "TEAMBot",
                author_username=self.bot_username,
                text=summary_text,
                timestamp=ended,
                kind="summary",
            )
            self.pipelines.index_messages([summary_doc])
            self._reply_text(message, f"Сессия {session.session_id} завершена.\n\n{summary_text}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to summarize session")
            self._reply_text(message, f"Не смог сформировать резюме: {exc}")

    def _handle_ask_command(self, message: Message) -> None:
        chat_id = message.chat.id
        raw = message.text or ""
        question = (extract_arguments(raw) or "").strip()
        if not question and message.reply_to_message and message.reply_to_message.text:
            question = message.reply_to_message.text.strip()
        if not question:
            self._reply_text(
                message,
                "Напишите вопрос после команды: /ask Что думаешь?\n"
                "Или ответьте командой /ask на сообщение, к которому относится вопрос.",
            )
            return

        recent_block = self._format_recent_buffer(chat_id)
        logger.info("Command /ask chat_id=%s question=%r recent_lines=%s", chat_id, question[:200], len(self.recent_by_chat[chat_id]))
        self._run_opinion_flow(message, chat_id, question, recent_block)

    def _handle_text(self, message: Message) -> None:
        text = (message.text or "").strip()
        if not text or text.startswith("/"):
            return

        chat_id = message.chat.id
        indexed = self._to_indexed_message(message)
        addresses = self._user_addresses_bot(message)

        logger.info(
            "TEXT_IN chat_id=%s msg_id=%s from_id=%s addresses_bot=%s preview=%r entities=%s",
            chat_id,
            message.message_id,
            message.from_user.id if message.from_user else None,
            addresses,
            text[:120],
            [getattr(e, "type", None) for e in (message.entities or [])],
        )

        if message.from_user is None or message.from_user.id != self.bot_user_id:
            self.recent_by_chat[chat_id].append(indexed)

        # Важно: ответ на упоминание — ДО индексации в Pinecone. Иначе медленный embed/write
        # при активном listen блокирует обработку и бот «молчит» без ошибок в логе.
        if addresses:
            question = self._extract_question(message)
            if not question.strip():
                question = (
                    "Что ты думаешь о текущем обсуждении? Дай краткое взвешенное мнение по контексту чата."
                )

            recent_block = self._format_recent_buffer(chat_id)
            logger.info(
                "Address to bot chat_id=%s flags=%s question=%r buffer_lines=%s",
                chat_id,
                self._address_flags(message),
                question[:200],
                len(self.recent_by_chat[chat_id]),
            )
            self._run_opinion_flow(message, chat_id, question, recent_block)

        if chat_id in self.active_sessions:
            self.active_sessions[chat_id].messages.append(indexed)
            try:
                self.pipelines.index_messages([indexed])
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to index message")
                self._reply_text(message, f"Ошибка индексации: {exc}")

    def _to_indexed_message(self, message: Message) -> IndexedMessage:
        user = message.from_user
        chat = message.chat
        chat_name = chat.title or chat.username or str(chat.id)
        active_session = self.active_sessions.get(chat.id)

        author_name = "Unknown"
        author_username = ""
        user_id = 0
        if user is not None:
            author_name = f"{user.first_name or ''} {user.last_name or ''}".strip() or "Unknown"
            author_username = user.username or ""
            user_id = user.id

        msg_dt = datetime.fromtimestamp(message.date, tz=timezone.utc)
        return IndexedMessage(
            chat_id=chat.id,
            chat_name=chat_name,
            session_id=active_session.session_id if active_session else "no-session",
            message_id=message.message_id,
            user_id=user_id,
            author_name=author_name,
            author_username=author_username,
            text=message.text or "",
            timestamp=msg_dt,
        )

    def _all_bot_usernames_lower(self) -> set[str]:
        names: set[str] = set()
        if self.bot_username:
            names.add(self.bot_username.lower())
        if self._expected_username:
            names.add(self._expected_username)
        return names

    def _mention_in_plain_text(self, message: Message) -> bool:
        raw = message.text or ""
        if not raw:
            return False
        for uname in self._all_bot_usernames_lower():
            if not uname:
                continue
            if f"@{uname}".lower() in raw.lower():
                return True
            if re.search(rf"(?i)@{re.escape(uname)}\b", raw):
                return True
        return False

    def _text_mentions_bot_via_entities(self, message: Message) -> bool:
        raw = message.text or ""
        if not raw:
            return False
        for ent in message.entities or []:
            if getattr(ent, "type", None) == "mention":
                try:
                    chunk = extract_entity(raw, ent)
                except Exception:
                    logger.debug("extract_entity failed", exc_info=True)
                    continue
                if not chunk:
                    continue
                u = chunk[1:].lower() if chunk.startswith("@") else chunk.lower()
                if u in self._all_bot_usernames_lower():
                    return True
            if getattr(ent, "type", None) == "text_mention" and getattr(ent, "user", None):
                if self.bot_user_id and ent.user.id == self.bot_user_id:
                    return True
        return False

    def _is_reply_to_bot(self, message: Message) -> bool:
        reply = message.reply_to_message
        return bool(
            self.bot_user_id
            and reply
            and reply.from_user
            and reply.from_user.id == self.bot_user_id
        )

    def _user_addresses_bot(self, message: Message) -> bool:
        return (
            self._mention_in_plain_text(message)
            or self._text_mentions_bot_via_entities(message)
            or self._is_reply_to_bot(message)
        )

    def _address_flags(self, message: Message) -> dict[str, bool]:
        return {
            "plain_mention": self._mention_in_plain_text(message),
            "entity_mention": self._text_mentions_bot_via_entities(message),
            "reply_to_bot": self._is_reply_to_bot(message),
        }

    def _extract_question(self, message: Message) -> str:
        text = (message.text or "").strip()
        for uname in self._all_bot_usernames_lower():
            if uname:
                text = re.sub(rf"@{re.escape(uname)}", "", text, flags=re.IGNORECASE).strip()
        text = text.strip()
        if text:
            return text
        if message.reply_to_message and message.reply_to_message.text:
            return message.reply_to_message.text.strip()
        return ""

    def _format_recent_buffer(self, chat_id: int) -> str:
        buf = self.recent_by_chat.get(chat_id)
        if not buf:
            return "(в буфере ещё нет сообщений с момента запуска бота)"
        lines: list[str] = []
        for msg in buf:
            ts = msg.timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            uname = f"@{msg.author_username}" if msg.author_username else "-"
            lines.append(f"[{ts}] {msg.author_name} ({uname}): {msg.text}")
        return "\n".join(lines)

    @staticmethod
    def _build_transcript(messages: list[IndexedMessage]) -> str:
        lines = []
        for msg in messages:
            ts = msg.timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            username = f"@{msg.author_username}" if msg.author_username else "-"
            lines.append(f"[{ts}] {msg.author_name} ({username}): {msg.text}")
        return "\n".join(lines)


if __name__ == "__main__":
    setup_logging()
    setup_global_exception_logging()
    cfg = load_settings()
    app = TeamTelegramBot(cfg)
    app.start()
