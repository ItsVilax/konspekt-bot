import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_PATH = "F2LLM-v2-80M"
VECTORS_PATH = Path("vectors.npy")
CHUNKS_PATH = Path("chunks.json")
THRESHOLD = 0.4
TOP_K = 3


def load_index():
    if not VECTORS_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError("Индекс не найден. Сначала запустите python index.py.")
    model = SentenceTransformer(MODEL_PATH)
    vectors = np.load(VECTORS_PATH)
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return model, vectors, chunks


def search(query, model, vectors, chunks, user_id=None, threshold=THRESHOLD, top_k=TOP_K):
    query_vector = model.encode_query(query, normalize_embeddings=True).astype("float32")
    query_vector /= np.linalg.norm(query_vector)
    scores = vectors @ query_vector
    results, found_files = [], set()
    for i in np.argsort(scores)[::-1]:
        if scores[i] < threshold or len(results) == top_k:
            break
        chunk = chunks[i]
        if user_id is not None and chunk["user_id"] != user_id:
            continue
        if chunk["file"] in found_files:
            continue
        found_files.add(chunk["file"])
        results.append({**chunk, "score": float(scores[i])})
    return results


def print_results(query, results):
    print(f"Запрос: {query}")
    if not results:
        print("Ничего подходящего не найдено.")
        return
    for number, result in enumerate(results, 1):
        paragraphs = ", ".join(str(n) for n in result["paragraphs"])
        print(f"\n{number}. {result['user_id']}/{result['file']}, абзац {paragraphs}, сходство {result['score']:.2f}")
        print(result["text"])


if __name__ == "__main__":
    query_text = " ".join(sys.argv[1:]).strip() or input("Введите запрос: ").strip()
    if not query_text:
        sys.exit("Пустой запрос.")
    try:
        model, vectors, chunks = load_index()
    except FileNotFoundError as error:
        sys.exit(error)
    print_results(query_text, search(query_text, model, vectors, chunks))
