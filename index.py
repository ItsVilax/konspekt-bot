import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_PATH = "F2LLM-v2-80M"
NOTES_DIR = Path("notes")
VECTORS_PATH = Path("vectors.npy")
CHUNKS_PATH = Path("chunks.json")
TOKEN_MARGIN = 2
MAX_CHUNK_TOKENS = 256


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


def collect_chunks(model):
    limit = min(model.max_seq_length - TOKEN_MARGIN, MAX_CHUNK_TOKENS)
    chunks = []
    if not NOTES_DIR.exists():
        return chunks
    for user_dir in sorted(NOTES_DIR.iterdir()):
        if not user_dir.is_dir() or not user_dir.name.isdigit():
            continue
        user_id = int(user_dir.name)
        for path in sorted(user_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".docx"}:
                continue
            text = read_note(path)
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
            paragraphs = [p for p in paragraphs if p and not p.startswith("#")]
            for number, paragraph in enumerate(paragraphs, 1):
                for part in split_paragraph(paragraph, limit, model.tokenizer):
                    chunks.append({
                        "text": part,
                        "file": path.name,
                        "user_id": user_id,
                        "paragraphs": [number],
                    })
    return chunks


def build_index(model):
    chunks = collect_chunks(model)
    if chunks:
        vectors = model.encode_document(
            [chunk["text"] for chunk in chunks],
            normalize_embeddings=True,
            batch_size=32,
        ).astype("float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    else:
        vectors = np.zeros((0, model.get_sentence_embedding_dimension()), dtype="float32")
    np.save(VECTORS_PATH, vectors)
    CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return vectors, chunks


def main():
    if not NOTES_DIR.exists():
        print("Папка notes не найдена.")
        return
    model = SentenceTransformer(MODEL_PATH)
    vectors, chunks = build_index(model)
    if chunks:
        files_count = len({(chunk["user_id"], chunk["file"]) for chunk in chunks})
        print(f"Индекс готов: {len(chunks)} фрагментов из {files_count} файлов.")
    else:
        print("Индекс пуст. Пользователи ещё не загрузили конспекты.")


if __name__ == "__main__":
    main()
