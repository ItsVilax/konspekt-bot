import json

import numpy as np

import index

THRESHOLD = 0.4
TOP_K = 3
CACHE = {}


def load_user(user_id):
    if user_id not in CACHE:
        path = index.INDEX_DIR / f"{user_id}.npz"
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"].astype("float32")
            chunks = json.loads(data["chunks"].item())
        CACHE[user_id] = (vectors, chunks)
    return CACHE[user_id]


def search(user_id, query_vector, threshold=THRESHOLD, top_k=TOP_K):
    vectors, chunks = load_user(user_id)
    if not chunks:
        return []
    scores = vectors @ query_vector
    results, found_files = [], set()
    for number in np.argsort(scores)[::-1]:
        if scores[number] < threshold or len(results) == top_k:
            break
        chunk = chunks[number]
        if chunk["file"] in found_files:
            continue
        found_files.add(chunk["file"])
        results.append({**chunk, "score": float(scores[number])})
    return results
