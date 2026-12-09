import asyncio
import base64
import hashlib
import os
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import RetryAfter
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

import index
import search

NOTES_DIR = Path("notes")
DOC_EXTENSIONS = {".txt", ".md", ".docx"}
MAX_FILE_SIZE = 1_000_000
BATCH_SIZE = 32
QUERY_QUEUE = asyncio.Queue(maxsize=500)
INDEXING = set()
PENDING = set()
SEND_LOCK = asyncio.Lock()
SEND_AT = 0.0
WORKER = None


def file_key(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Я КонспектБот. Отправьте конспект файлом .md, .txt или .docx, "
        "а затем задайте вопрос текстом. Я найду подходящие фрагменты "
        "только в ваших конспектах."
    )


async def send_message(app, chat_id, text, reply_markup=None):
    global SEND_AT
    async with SEND_LOCK:
        now = asyncio.get_running_loop().time()
        delay = SEND_AT - now
        SEND_AT = max(now, SEND_AT) + 0.04
    if delay > 0:
        await asyncio.sleep(delay)
    for attempt in range(2):
        try:
            await app.bot.send_message(chat_id, text, reply_markup=reply_markup)
            return
        except RetryAfter as error:
            if attempt == 1:
                return
            delay = error.retry_after
            if hasattr(delay, "total_seconds"):
                delay = delay.total_seconds()
            await asyncio.sleep(delay)
        except Exception:
            return


async def send_answer(app, chat_id, results):
    parts = []
    rows = []
    for result in results:
        paragraphs = ", ".join(str(number) for number in result["paragraphs"])
        part = (
            f"📄 {result['file']}, абзац {paragraphs}\n"
            f"Сходство: {result['score']:.2f}\n\n"
            f"{result['text']}"
        )
        parts.append(part[:900])
        key = file_key(result["file"])
        rows.append([InlineKeyboardButton("Открыть файл", callback_data=f"file:{key}")])
    text = "\n\n".join(parts)
    await send_message(app, chat_id, text, InlineKeyboardMarkup(rows))


async def reindex(app, user_id, chat_id):
    try:
        while True:
            await asyncio.to_thread(index.build_index, user_id)
            search.CACHE.pop(user_id, None)
            if user_id not in PENDING:
                break
            PENDING.discard(user_id)
        await send_message(app, chat_id, "Индекс обновлён.")
    except Exception:
        await send_message(app, chat_id, "Не удалось обновить индекс.")
    finally:
        INDEXING.discard(user_id)
        PENDING.discard(user_id)


def schedule_reindex(app, user_id, chat_id):
    if user_id in INDEXING:
        PENDING.add(user_id)
        return
    INDEXING.add(user_id)
    app.create_task(reindex(app, user_id, chat_id))


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    document = update.message.document
    filename = Path(document.file_name or "").name
    if not filename or filename in {".", ".."}:
        await update.message.reply_text("Некорректное имя файла.")
        return
    if Path(filename).suffix.lower() not in DOC_EXTENSIONS:
        await update.message.reply_text("Поддерживаются файлы .md, .txt и .docx.")
        return
    if document.file_size and document.file_size > MAX_FILE_SIZE:
        await update.message.reply_text("Файл слишком большой. Максимум 1 МБ.")
        return
    user_dir = NOTES_DIR / str(update.effective_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    root = user_dir.resolve()
    try:
        destination = (user_dir / filename).resolve()
    except OSError:
        await update.message.reply_text("Некорректное имя файла.")
        return
    if destination.parent != root:
        await update.message.reply_text("Некорректное имя файла.")
        return
    try:
        telegram_file = await document.get_file()
        await telegram_file.download_to_drive(destination)
    except Exception:
        await update.message.reply_text("Не удалось сохранить файл. Попробуйте ещё раз.")
        return
    schedule_reindex(context.application, update.effective_user.id, update.effective_chat.id)
    await update.message.reply_text("Файл сохранён, индексирую.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await QUERY_QUEUE.put({
        "user_id": update.effective_user.id,
        "chat_id": update.effective_chat.id,
        "text": update.message.text,
    })


async def query_worker(app):
    while True:
        job = await QUERY_QUEUE.get()
        batch = [job]
        while len(batch) < BATCH_SIZE:
            try:
                batch.append(QUERY_QUEUE.get_nowait())
            except asyncio.QueueEmpty:
                break
        try:
            vectors = await asyncio.to_thread(index.encode_queries, [item["text"] for item in batch])
        except Exception:
            for item in batch:
                app.create_task(send_message(app, item["chat_id"], "Ошибка обработки запроса."))
            continue
        for item, vector in zip(batch, vectors):
            try:
                results = search.search(item["user_id"], vector)
            except FileNotFoundError:
                if item["user_id"] in INDEXING:
                    text = "Конспект ещё индексируется, попробуйте через несколько секунд."
                else:
                    text = "Сначала отправьте конспект файлом .md, .txt или .docx."
                app.create_task(send_message(app, item["chat_id"], text))
                continue
            except Exception:
                app.create_task(send_message(app, item["chat_id"], "Ошибка обработки запроса."))
                continue
            if not results:
                app.create_task(send_message(
                    app,
                    item["chat_id"],
                    "Ничего подходящего в ваших конспектах не найдено. Попробуйте переформулировать вопрос.",
                ))
                continue
            app.create_task(send_answer(app, item["chat_id"], results))


async def send_file(update: Update, context: ContextTypes.DEFAULT_TYPE):
    callback = update.callback_query
    if callback.message is None or callback.message.chat.type != "private":
        await callback.answer("Доступно только в личном чате.", show_alert=True)
        return
    await callback.answer()
    key = callback.data.removeprefix("file:")
    user_dir = NOTES_DIR / str(callback.from_user.id)
    if user_dir.is_dir():
        root = user_dir.resolve()
        for path in user_dir.iterdir():
            if path.is_file() and path.resolve().parent == root and file_key(path.name) == key:
                with path.open("rb") as file:
                    await callback.message.reply_document(document=file)
                return
    await callback.message.reply_text("Файл не найден.")


async def post_init(app):
    global WORKER
    WORKER = asyncio.create_task(query_worker(app))


async def post_shutdown(app):
    if WORKER is not None:
        WORKER.cancel()
        try:
            await WORKER
        except asyncio.CancelledError:
            pass
        except Exception:
            pass


def main():
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Не задана переменная окружения TELEGRAM_BOT_TOKEN.")
        return
    index.load_model()
    application = (
        Application.builder()
        .token(token)
        .concurrent_updates(32)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    application.add_handler(CommandHandler("start", start, filters=filters.ChatType.PRIVATE))
    application.add_handler(MessageHandler(filters.ChatType.PRIVATE & filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.ChatType.PRIVATE & filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(CallbackQueryHandler(send_file, pattern="^file:"))
    application.run_polling()


if __name__ == "__main__":
    main()
