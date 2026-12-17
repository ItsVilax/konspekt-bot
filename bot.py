import hashlib
import os
import re
from pathlib import Path

import telebot
from dotenv import load_dotenv
from telebot import types

import index

NOTES_DIR = Path("notes")
DOC_EXTENSIONS = (".txt", ".md", ".docx")
MAX_FILE_SIZE = 1_000_000
TEST_USER_ID = 0
TEST_QUESTION_RE = re.compile(r"^/test(?:\s+(.*))?$", re.DOTALL)

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TOKEN:
    raise SystemExit("Не задана переменная окружения TELEGRAM_BOT_TOKEN.")

bot = telebot.TeleBot(TOKEN)


def file_key(name):
    return hashlib.md5(name.encode("utf-8")).hexdigest()[:16]


def send_results(chat_id, results, test_mode=False):
    prefix = "file:test:" if test_mode else "file:"
    for result in results:
        text = (
            f"📄 {result['file']}, абзац {result['paragraph']}\n"
            f"Сходство: {result['score']:.2f}\n\n"
            f"{result['text'][:900]}"
        )
        keyboard = types.InlineKeyboardMarkup()
        keyboard.add(types.InlineKeyboardButton(
            "Открыть файл",
            callback_data=prefix + file_key(result["file"]),
        ))
        bot.send_message(chat_id, text, reply_markup=keyboard)


def send_test_document(chat_id):
    test_dir = NOTES_DIR / str(TEST_USER_ID)
    if not test_dir.is_dir():
        return
    for path in sorted(test_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in DOC_EXTENSIONS:
            with path.open("rb") as file:
                bot.send_document(chat_id, file)
            return


@bot.message_handler(commands=["start"], chat_types=["private"])
def start(message):
    bot.send_message(
        message.chat.id,
        "Я КонспектБот. Пришлите конспект (.md, .txt или .docx) и задайте "
        "вопрос. Отвечу по вашим записям. Проверка: /test вопрос",
    )


@bot.message_handler(content_types=["document"], chat_types=["private"])
def handle_document(message):
    document = message.document
    filename = Path(document.file_name or "").name
    if not filename or filename in (".", ".."):
        bot.reply_to(message, "Некорректное имя файла.")
        return
    if Path(filename).suffix.lower() not in DOC_EXTENSIONS:
        bot.reply_to(message, "Поддерживаются файлы .md, .txt и .docx.")
        return
    if document.file_size and document.file_size > MAX_FILE_SIZE:
        bot.reply_to(message, "Файл слишком большой. Максимум 1 МБ.")
        return

    user_id = message.from_user.id
    user_dir = NOTES_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    try:
        file_info = bot.get_file(document.file_id)
        data = bot.download_file(file_info.file_path)
        (user_dir / filename).write_bytes(data)
    except Exception:
        bot.reply_to(message, "Не удалось сохранить файл. Попробуйте ещё раз.")
        return

    try:
        index.build_index(user_id)
    except Exception:
        bot.reply_to(message, "Файл сохранён, но индекс не удалось обновить.")
        return
    bot.reply_to(message, "Файл сохранён и добавлен в индекс. Теперь задайте вопрос.")


@bot.message_handler(content_types=["text"], chat_types=["private"])
def handle_question(message):
    text = (message.text or "").strip()
    test_match = TEST_QUESTION_RE.match(text)
    if test_match:
        question = (test_match.group(1) or "").strip()
        if not question:
            bot.reply_to(message, "Использование: /test вопрос")
            send_test_document(message.chat.id)
            return
        results = index.search(TEST_USER_ID, question)
        if results is None:
            if not (NOTES_DIR / str(TEST_USER_ID)).is_dir():
                bot.reply_to(message, "Тестовый конспект не найден.")
                return
            try:
                index.build_index(TEST_USER_ID)
            except Exception:
                bot.reply_to(message, "Не удалось построить индекс тестового конспекта.")
                return
            results = index.search(TEST_USER_ID, question)
        if not results:
            bot.reply_to(
                message,
                "Ничего подходящего в тестовом конспекте не найдено. Попробуйте переформулировать вопрос.",
            )
            return
        send_results(message.chat.id, results, test_mode=True)
        return
    if text.startswith("/"):
        return
    user_id = message.from_user.id
    results = index.search(user_id, text)
    if results is None:
        bot.reply_to(message, "Сначала отправьте конспект файлом .md, .txt или .docx.")
        return
    if not results:
        bot.reply_to(
            message,
            "Ничего подходящего в ваших конспектах не найдено. Попробуйте переформулировать вопрос.",
        )
        return
    send_results(message.chat.id, results)


@bot.callback_query_handler(func=lambda call: call.data.startswith("file:"))
def send_file(call):
    if call.message.chat.type != "private":
        bot.answer_callback_query(call.id, "Доступно только в личном чате.", show_alert=True)
        return
    bot.answer_callback_query(call.id)
    data = call.data[len("file:"):]
    if data.startswith("test:"):
        key = data[len("test:"):]
        user_dir = NOTES_DIR / str(TEST_USER_ID)
    else:
        key = data
        user_dir = NOTES_DIR / str(call.from_user.id)
    if user_dir.is_dir():
        for path in user_dir.iterdir():
            if path.is_file() and file_key(path.name) == key:
                with path.open("rb") as file:
                    bot.send_document(call.message.chat.id, file)
                return
    bot.send_message(call.message.chat.id, "Файл не найден.")


if __name__ == "__main__":
    bot.infinity_polling()
