import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_PATH = "F2LLM-v2-80M"
NOTES_DIR = Path("notes")
INDEX_DIR = Path("index")
MAX_CHUNK_TOKENS = 256
THRESHOLD = 0.4
TOP_K = 3

model = SentenceTransformer(MODEL_PATH)


def count_tokens(text):
    return len(model.tokenizer(text, add_special_tokens=False)["input_ids"])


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


def split_paragraph(paragraph):
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while count_tokens(sentence) > MAX_CHUNK_TOKENS:
            words = sentence.split()
            half = max(1, len(words) // 2)
            sentences.append(" ".join(words[:half]))
            sentence = " ".join(words[half:])
        if sentence:
            sentences.append(sentence)

    parts = []
    current = ""
    for sentence in sentences:
        candidate = (current + " " + sentence).strip()
        if current and count_tokens(candidate) > MAX_CHUNK_TOKENS:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def collect_chunks(user_id):
    user_dir = NOTES_DIR / str(user_id)
    chunks = []
    if not user_dir.is_dir():
        return chunks
    for path in sorted(user_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".txt", ".md", ".docx"):
            continue
        text = read_note(path)
        paragraphs = re.split(r"\n\s*\n", text)
        for number, paragraph in enumerate(paragraphs, 1):
            paragraph = paragraph.strip()
            if not paragraph or paragraph.startswith("#"):
                continue
            for part in split_paragraph(paragraph):
                chunks.append({
                    "text": part,
                    "file": path.name,
                    "paragraph": number,
                })
    return chunks


def build_index(user_id):
    chunks = collect_chunks(user_id)
    if chunks:
        texts = [chunk["text"] for chunk in chunks]
        vectors = model.encode_document(texts, normalize_embeddings=True).astype("float32")
    else:
        vectors = np.zeros((0, model.get_sentence_embedding_dimension()), dtype="float32")

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / f"{user_id}.npy", vectors)
    (INDEX_DIR / f"{user_id}.json").write_text(
        json.dumps(chunks, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(chunks)


def search(user_id, query):
    vectors_path = INDEX_DIR / f"{user_id}.npy"
    chunks_path = INDEX_DIR / f"{user_id}.json"
    if not vectors_path.exists() or not chunks_path.exists():
        return None

    vectors = np.load(vectors_path)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not chunks:
        return []

    query_vector = model.encode_query([query], normalize_embeddings=True)[0].astype("float32")
    scores = vectors @ query_vector

    results = []
    found_files = set()
    for number in np.argsort(scores)[::-1]:
        if scores[number] < THRESHOLD or len(results) == TOP_K:
            break
        chunk = chunks[number]
        if chunk["file"] in found_files:
            continue
        found_files.add(chunk["file"])
        results.append({
            "text": chunk["text"],
            "file": chunk["file"],
            "paragraph": chunk["paragraph"],
            "score": float(scores[number]),
        })
    return results


def main():
    if not NOTES_DIR.exists():
        print("Папка notes не найдена.")
        return
    total = 0
    for user_dir in sorted(NOTES_DIR.iterdir()):
        if user_dir.is_dir() and user_dir.name.isdigit():
            count = build_index(int(user_dir.name))
            total += count
            print(f"{user_dir.name}: {count} фрагментов")
    print(f"Готово: {total} фрагментов")


if __name__ == "__main__":
    main()
