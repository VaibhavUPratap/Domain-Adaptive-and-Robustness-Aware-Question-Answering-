"""Select a reproducible, deduplicated DAPT sample from the TechQA release."""

import bz2
import heapq
import json
from collections import Counter

from src.utils.experiment_io import read_json, text_hash


def documents(path):
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield from json.loads(line)


def get_exclusions(question_files, doc_files):
    ids = {doc_id for path in question_files for row in read_json(path)
           for doc_id in row["DOC_IDS"]}
    hashes = set()
    found = set()
    for path in doc_files:
        items = read_json(path)
        present = ids.intersection(items)
        found.update(present)
        hashes.update(text_hash(items[doc_id]["text"]) for doc_id in present)
    if ids - found:
        raise ValueError(f"No reference text for {len(ids - found)} excluded IDs.")
    return ids, hashes


def sample(path, count, seed, excluded_ids, excluded_hashes):
    selected = {}
    heap = []
    counts = Counter()
    for doc in documents(path):
        counts["scanned"] += 1
        doc_id = str(doc["id"])
        text = doc["text"]
        if doc_id in excluded_ids:
            counts["excluded_id"] += 1
            continue
        if not text or not text.strip():
            counts["empty"] += 1
            continue
        digest = text_hash(text)
        if digest in excluded_hashes:
            counts["excluded_text"] += 1
            continue
        priority = int(text_hash(f"{seed} {digest}"), 16)
        previous = selected.get(digest)
        if previous:
            counts["duplicates_of_selected_text"] += 1
            if (doc_id, text) < (previous["document_id"], previous["text"]):
                selected[digest] = {"document_id": doc_id, "text_sha256": digest, "text": text}
            continue
        if len(heap) == count and priority >= -heap[0][0]:
            continue
        if len(heap) == count:
            _, removed = heapq.heappop(heap)
            del selected[removed]
        heapq.heappush(heap, (-priority, digest))
        selected[digest] = {"document_id": doc_id, "text_sha256": digest, "text": text}
    ordered = [selected[digest] for _, digest in sorted(heap, reverse=True)]
    if len(ordered) != count or len({row["document_id"] for row in ordered}) != count:
        raise ValueError("The sampled corpus did not supply enough unique document IDs and text hashes.")
    return ordered, dict(counts)
