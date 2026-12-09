import json
import re
import threading
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_PATH = "F2LLM-v2-80M"
NOTES_DIR = Path("notes")
INDEX_DIR = Path("index")
TOKEN_MARGIN = 2
MAX_CHUNK_TOKENS = 256
BATCH_SIZE = 32
MODEL = None
LOCK = threading.Lock()


def count_tokens(text, tokenizer):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def read_note(path):
    if path.suffix.lower() == ".docx":
        from docx import Document

        document = Document(path)
        paragraphs = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n\n".join(p.strip() for p in paragraphs if p.strip())
    return path.read_text(encoding="utf-8")


def split_sentences(paragraph, limit, tokenizer):
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while count_tokens(sentence, tokenizer) > limit:
            words = sentence.split()
            middle = max(1, len(words) // 2)
            sentences.append(" ".join(words[:middle]))
            sentence = " ".join(words[middle:])
        if sentence:
            sentences.append(sentence)
    return sentences


def split_paragraph(paragraph, limit, tokenizer):
    parts, current = [], ""
    for sentence in split_sentences(paragraph, limit, tokenizer):
        candidate = (current + " " + sentence).strip()
        if current and count_tokens(candidate, tokenizer) > limit:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def load_model():
    global MODEL
    MODEL = SentenceTransformer(MODEL_PATH)
    MODEL.encode_query("warmup", normalize_embeddings=True)
    return MODEL


def encode_queries(texts):
    with LOCK:
        return MODEL.encode_query(texts, normalize_embeddings=True).astype("float32")


def encode_documents(texts):
    with LOCK:
        return MODEL.encode_document(
            texts,
            normalize_embeddings=True,
            batch_size=BATCH_SIZE,
        ).astype("float32")


def collect_chunks(user_id):
    limit = min(MODEL.max_seq_length - TOKEN_MARGIN, MAX_CHUNK_TOKENS)
    user_dir = NOTES_DIR / str(user_id)
    chunks = []
    if not user_dir.is_dir():
        return chunks
    for path in sorted(user_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".docx"}:
            continue
        text = read_note(path)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
        paragraphs = [p for p in paragraphs if p and not p.startswith("#")]
        for number, paragraph in enumerate(paragraphs, 1):
            for part in split_paragraph(paragraph, limit, MODEL.tokenizer):
                chunks.append({
                    "text": part,
                    "file": path.name,
                    "paragraphs": [number],
                })
    return chunks


def build_index(user_id):
    chunks = collect_chunks(user_id)
    parts = [chunks[i:i + BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
    vectors = [encode_documents([chunk["text"] for chunk in part]) for part in parts]
    if vectors:
        vectors = np.vstack(vectors).astype("float32")
    else:
        vectors = np.zeros((0, MODEL.get_sentence_embedding_dimension()), dtype="float32")
    INDEX_DIR.mkdir(exist_ok=True)
    path = INDEX_DIR / f"{user_id}.npz"
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("wb") as file:
        np.savez(file, vectors=vectors, chunks=np.array(json.dumps(chunks, ensure_ascii=False)))
    tmp.replace(path)
    return len(chunks)


def main():
    if not NOTES_DIR.exists():
        print("Папка notes не найдена.")
        return
    load_model()
    total = 0
    for user_dir in sorted(NOTES_DIR.iterdir()):
        if not user_dir.is_dir() or not user_dir.name.isdigit():
            continue
        count = build_index(int(user_dir.name))
        total += count
        print(f"{user_dir.name}: {count} фрагментов")
    print(f"Готово: {total} фрагментов")


if __name__ == "__main__":
    main()
