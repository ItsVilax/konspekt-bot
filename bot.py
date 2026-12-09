import asyncio
import hashlib
import os
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

import index
import search

NOTES_DIR = Path("notes")
DOC_EXTENSIONS = {".txt", ".md", ".docx"}


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Я КонспектБот. Отправьте конспект файлом .md, .txt или .docx, "
        "а затем задайте вопрос текстом. Я найду подходящие фрагменты "
        "только в ваших конспектах."
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    document = update.message.document
    filename = Path(document.file_name or "").name
    if Path(filename).suffix.lower() not in DOC_EXTENSIONS:
        await update.message.reply_text("Поддерживаются файлы .md, .txt и .docx.")
        return
    user_dir = NOTES_DIR / str(update.effective_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    destination = user_dir / filename
    try:
        telegram_file = await document.get_file()
        await telegram_file.download_to_drive(destination)
    except Exception:
        await update.message.reply_text("Не удалось сохранить файл. Попробуйте ещё раз.")
        return
    model, vectors, chunks = context.application.bot_data["index"]
    try:
        vectors, chunks = await asyncio.to_thread(index.build_index, model)
    except Exception:
        await update.message.reply_text("Файл сохранён, но индекс не удалось обновить.")
        return
    context.application.bot_data["index"] = (model, vectors, chunks)
    await update.message.reply_text(
        "Файл добавлен в индекс. Теперь отправьте вопрос отдельным текстовым сообщением."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    model, vectors, chunks = context.application.bot_data["index"]
    if not any(chunk["user_id"] == user_id for chunk in chunks):
        await update.message.reply_text(
            "Сначала отправьте конспект файлом .md, .txt или .docx."
        )
        return
    results = search.search(update.message.text, model, vectors, chunks, user_id)
    if not results:
        await update.message.reply_text(
            "Ничего подходящего в ваших конспектах не найдено. Попробуйте переформулировать вопрос."
        )
        return
    for result in results:
        paragraphs = ", ".join(str(n) for n in result["paragraphs"])
        text = (
            f"📄 {result['file']}, абзац {paragraphs}\n"
            f"Сходство: {result['score']:.2f}\n\n"
            f"{result['text']}"
        )
        file_key = hashlib.md5(result["file"].encode("utf-8")).hexdigest()[:16]
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("Открыть файл", callback_data=f"file:{file_key}")
        ]])
        await update.message.reply_text(text, reply_markup=keyboard)


async def send_file(update: Update, context: ContextTypes.DEFAULT_TYPE):
    callback = update.callback_query
    await callback.answer()
    file_key = callback.data.removeprefix("file:")
    user_dir = NOTES_DIR / str(callback.from_user.id)
    if user_dir.is_dir():
        for path in user_dir.iterdir():
            if path.is_file() and hashlib.md5(path.name.encode("utf-8")).hexdigest()[:16] == file_key:
                with path.open("rb") as file:
                    await callback.message.reply_document(document=file)
                return
    await callback.message.reply_text("Файл не найден.")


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
    try:
        index_data = search.load_index()
    except FileNotFoundError as error:
        print(error)
        return
    application = Application.builder().token(token).build()
    application.bot_data["index"] = index_data
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(CallbackQueryHandler(send_file, pattern="^file:"))
    application.run_polling()


if __name__ == "__main__":
    main()
