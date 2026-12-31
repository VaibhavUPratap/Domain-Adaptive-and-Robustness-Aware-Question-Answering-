"""Build TechQA perturbation patches while retaining the original evaluation inputs."""

import re

from src.utils.experiment_io import unique_index

ATTACKS = ("version_swap", "error_code", "product_alias", "paraphrase", "formatting", "typo")
VERSION = re.compile(r"(?i)\b(?:v(?:ersion)?\s*)?\d+\.\d+(?:\.\d+)*\b")
ERROR_CODE = re.compile(r"\b(?:[A-Z]{2,}[0-9]{2,}[A-Z]?|SQLCODE\s*=\s*-?\d+)\b")
EXPLICIT_QUESTION_CODE = re.compile(r"\b(?:SQL\d{4}[A-Z]|SQLCODE\s*=\s*-?\d+)\b", re.I)
IBM_MESSAGE_CODE = re.compile(r"\b[A-Z]{2,6}\d{4,6}[A-Z]\b")
TYPO = re.compile(r"\b(?:issue|problem|running|using|install|configure|getting)\b", re.I)


def near_miss(match):
    start = max(index for index, char in enumerate(match) if char.isdigit())
    return match[:start] + str((int(match[start]) + 1) % 10) + match[start + 1:]


def transpose(word):
    for index in range(len(word) - 2, 0, -1):
        if word[index] != word[index + 1]:
            return word[:index] + word[index + 1] + word[index] + word[index + 2:]
    return word


def build_patches(row, docs, aliases, paraphrases, *, extended_error_codes=False):
    question = row["QUESTION_TEXT"]
    qid = row["QUESTION_ID"]
    edited = "\n" + question + "\n"
    if question.strip() and edited.strip() == question.strip():
        yield "formatting", {"question_text": edited}, False
    typo = TYPO.sub(lambda match: transpose(match.group()), question, count=1)
    if typo != question:
        yield "typo", {"question_text": typo}, True
    for original, alias in sorted(aliases.items(), key=lambda pair: (-len(pair[0]), pair[0])):
        pattern = r"(?<!\w)" + re.escape(original) + r"(?!\w)"
        altered = re.sub(pattern, lambda _: alias, question, count=1, flags=re.I)
        if altered != question:
            yield "product_alias", {"question_text": altered}, True
            break
    if qid in paraphrases and paraphrases[qid].strip() and paraphrases[qid] != question:
        yield "paraphrase", {"question_text": paraphrases[qid]}, True
    if row["ANSWERABLE"] != "Y":
        return
    doc_id = row["DOCUMENT"]
    text = docs[doc_id]["text"]
    start, end = int(row["START_OFFSET"]), int(row["END_OFFSET"])
    answer = row["ANSWER"]
    if text[start:end] != answer:
        return
    for tag, pattern in (("version_swap", VERSION), ("error_code", ERROR_CODE)):
        question_code = EXPLICIT_QUESTION_CODE.search(question) if tag == "error_code" else None
        if tag == "error_code" and question_code is None and extended_error_codes:
            question_code = IBM_MESSAGE_CODE.search(question)
        if question_code and question_code.group().casefold() not in answer.casefold():
            code = near_miss(question_code.group())
            changed = f"For {code} only, compare the returned diagnostic status with the expected result."
        else:
            changed = pattern.sub(lambda match: near_miss(match.group()), answer, count=1)
        if changed != answer and changed not in text:
            # Append the foil so the source evidence and all original offsets remain intact.
            suffix = "\n\nTroubleshooting note\n" + changed
            assert (text + suffix)[start:end] == answer
            yield tag, {"append_to_document": {"document_id": doc_id, "text": suffix}}, True


def approved_patch(patch, review):
    decision = review.get("approved")
    if decision is not None:
        if not isinstance(decision, bool):
            raise ValueError("A patch review decision must be true, false, or null.")
        return decision
    return patch["review_status"] == "automatic_whitespace_check"


def keyed(rows):
    return unique_index((dict(row, attack_key=(row["attack"], row["question_id"])) for row in rows),
                        "attack_key")
