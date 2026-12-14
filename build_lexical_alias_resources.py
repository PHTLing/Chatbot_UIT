import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from pyvi import ViTokenizer
except Exception:
    ViTokenizer = None


DEFAULT_TRAIN_PATH = r"data_csv\train.csv"
DEFAULT_VAL_PATH = r"data_csv\val.csv"
DEFAULT_OUTPUT_DIR = r"resources\mined_vocabulary"
DEFAULT_EMBEDDING_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"

REQUIRED_COLUMNS = ["index", "context", "article", "document", "question", "extractive answer", "abstractive answer", "yes/no"]

ALIAS_SIMILARITY_MIN = 0.76
ALIAS_REVIEW_THRESHOLD = 0.82
ALIAS_AUTO_THRESHOLD = 0.92
ALIAS_MIN_SUPPORT_AUTO = 2
ALIAS_MAX_PER_ROW = 8
QUESTION_NGRAM_MAX = 4
EVIDENCE_NGRAM_MAX = 5
MAX_CONTEXT_SENTENCES = 3

STOP_WORDS = {
    "là", "của", "và", "các", "những", "cho", "trong", "về", "việc", "một", "khi", "thì", "theo", "với",
    "tại", "này", "đó", "như", "đến", "từ", "hay", "nào", "gì", "ai", "bao", "nhiêu", "thế", "sao",
    "được", "bị", "có", "cần", "phải", "sẽ", "để", "có_thể", "đối_với", "liên_quan", "quy_định"
}
NEGATION_WORDS = {"không", "chưa", "chẳng", "chả", "không_được", "không_có"}
GENERIC_SINGLE_TOKENS = {
    "sinh_viên", "trường", "khoa", "môn", "học", "người", "đơn_vị", "quy_định", "điều", "khoản", "điểm",
    "chương", "năm", "học_kỳ", "thời_gian", "trường_hợp"
}
SLANG_REPLACEMENTS = {r"\bko\b": "không", r"\bkhong\b": "không", r"\bk0\b": "không"}

ACRONYM_COLON_PATTERN = re.compile(r"(?<!\w)([A-ZĐ][A-ZĐ0-9./\-]{1,15})\s*[:=]\s*([^\n;|]{2,120})")
CANONICAL_PAREN_ACRONYM_PATTERN = re.compile(r"([A-ZÀ-ỸĐa-zà-ỹđ][^()\n;|]{2,100}?)\s*\(\s*([A-ZĐ][A-ZĐ0-9./\-]{1,15})\s*\)")
CANONICAL_PIPE_CODE_PATTERN = re.compile(r"([A-ZÀ-ỸĐa-zà-ỹđ][^\n|]{3,100}?)\s*\|\s*([A-ZĐ][A-ZĐ0-9./\-]{1,15})(?=\s*(?:\||$))")
ACRONYM_IS_PATTERN = re.compile(r"(?<!\w)([A-ZĐ][A-ZĐ0-9./\-]{1,15})\s+(?:là|viết\s+tắt\s+của)\s+([^\n.;]{2,120})", re.I)
STANDALONE_UPPER_PATTERN = re.compile(r"(?<!\w)[A-ZĐ]{2,12}(?:[./\-][A-ZĐ0-9]{1,12})*(?!\w)")
ALPHANUM_CODE_PATTERN = re.compile(r"(?<!\w)[A-ZĐ]{1,8}\d{2,6}(?:[./\-][A-ZĐ0-9]{1,8})*(?!\w)")
DOCUMENT_CODE_PATTERN = re.compile(r"(?<!\w)\d{1,5}\s*/\s*[A-ZĐ0-9.\-]{2,30}(?!\w)", re.I)


def normalize_column_name(name):
    name = unicodedata.normalize("NFC", str(name or "")).strip().lower()
    name = re.sub(r"\s+", " ", name)
    return name.strip(" ,;:")


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = text.strip().lower()
    for pattern, replacement in SLANG_REPLACEMENTS.items():
        text = re.sub(pattern, replacement, text, flags=re.I)
    return re.sub(r"\s+", " ", text)


def normalize_key(text):
    text = normalize_text(text)
    text = re.sub(r"[^\wÀ-ỹĐđ./\-]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def segment_text(text):
    text = normalize_text(text)
    if not text:
        return []
    if ViTokenizer is not None:
        try:
            return [token for token in ViTokenizer.tokenize(text).split() if token.strip()]
        except Exception:
            pass
    return re.findall(r"[\wÀ-ỹĐđ./\-]+", text, flags=re.UNICODE)


def clean_surface(text):
    text = unicodedata.normalize("NFC", str(text or "")).strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.;,:|-–—")


def read_dataset(path, split_name):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy file {split_name}: {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path)
    df = df.rename(columns={column: normalize_column_name(column) for column in df.columns})
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{split_name} thiếu các cột: {missing}. Các cột hiện có: {list(df.columns)}")
    df = df[REQUIRED_COLUMNS].copy()
    df["split"] = split_name
    df["source_row"] = df["index"].astype(str)
    return df


def load_train_val(train_path, val_path):
    train_df = read_dataset(train_path, "train")
    val_df = read_dataset(val_path, "val")
    merged = pd.concat([train_df, val_df], ignore_index=True)
    merged = merged.dropna(subset=["context", "question"]).copy()
    for column in REQUIRED_COLUMNS:
        merged[column] = merged[column].fillna("").astype(str)
    return merged


def split_sentences(text):
    text = unicodedata.normalize("NFC", str(text or "")).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;:])\s+|\n+", text)
    return [clean_surface(part) for part in parts if len(clean_surface(part)) >= 4]


def token_set(text):
    return set(segment_text(text))


def lexical_overlap_score(a, b):
    a_tokens = token_set(a)
    b_tokens = token_set(b)
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / max(1, min(len(a_tokens), len(b_tokens)))


def choose_context_sentences(question, context, extractive_answer, max_sentences=MAX_CONTEXT_SENTENCES):
    sentences = split_sentences(context)
    extractive_n = normalize_key(extractive_answer)
    question_tokens = token_set(question)
    scored = []
    for sentence in sentences:
        sentence_n = normalize_key(sentence)
        sentence_tokens = token_set(sentence)
        lexical = len(question_tokens & sentence_tokens) / max(1, len(question_tokens))
        answer_bonus = 1.0 if extractive_n and extractive_n in sentence_n else 0.0
        scored.append((answer_bonus * 3.0 + lexical, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected, seen = [], set()
    for _, sentence in scored:
        key = normalize_key(sentence)
        if key and key not in seen:
            selected.append(sentence)
            seen.add(key)
        if len(selected) >= max_sentences:
            break
    return selected


def generate_content_ngrams(text, max_n):
    raw_tokens = segment_text(text)
    filtered = [token for token in raw_tokens if token not in STOP_WORDS and len(token) >= 2]
    phrases = set()
    for n in range(1, max_n + 1):
        for start in range(0, len(filtered) - n + 1):
            gram = filtered[start:start + n]
            phrase = clean_surface(" ".join(gram).replace("_", " "))
            if len(phrase) < 3 or len(phrase) > 80:
                continue
            if n == 1 and normalize_key(phrase).replace(" ", "_") in GENERIC_SINGLE_TOKENS:
                continue
            if all(token in STOP_WORDS for token in gram):
                continue
            phrases.add(phrase)
    return sorted(phrases, key=lambda value: (len(segment_text(value)), len(value)))


def contains_negation(text):
    return bool(set(segment_text(text)) & NEGATION_WORDS)

def is_code_like(text):
    text = str(text or "").strip()

    return bool(
        re.fullmatch(
            r"[A-ZĐ]{2,12}(?:[./\-][A-ZĐ0-9]{1,12})*",
            text
        )
    )


def valid_alias_pair(alias, canonical):
    alias_key = normalize_key(alias)
    canonical_key = normalize_key(canonical)
    if not alias_key or not canonical_key or alias_key == canonical_key:
        return False
    alias_tokens = segment_text(alias_key)
    canonical_tokens = segment_text(canonical_key)
    if not alias_tokens or not canonical_tokens:
        return False
    if len(alias_tokens) == 1 and len(alias_tokens[0]) <= 2:
        return False
    if len(canonical_tokens) == 1 and len(canonical_tokens[0]) <= 2:
        return False
    ratio = len(alias_tokens) / max(1, len(canonical_tokens))
    if ratio < 0.33 or ratio > 3.0:
        return False
    if contains_negation(alias) != contains_negation(canonical):
        return False
    if lexical_overlap_score(alias, canonical) >= 0.80:
        return False
    return True


def extract_explicit_acronym_pairs(text):
    text = unicodedata.normalize("NFC", str(text or ""))
    candidates = []
    for match in ACRONYM_COLON_PATTERN.finditer(text):
        candidates.append((clean_surface(match.group(1)), clean_surface(match.group(2)), "explicit_colon", 1.00))
    for match in CANONICAL_PAREN_ACRONYM_PATTERN.finditer(text):
        candidates.append((clean_surface(match.group(2)), clean_surface(match.group(1)), "canonical_parentheses", 0.98))
    for match in CANONICAL_PIPE_CODE_PATTERN.finditer(text):
        candidates.append((clean_surface(match.group(2)), clean_surface(match.group(1)), "table_pipe", 0.95))
    for match in ACRONYM_IS_PATTERN.finditer(text):
        candidates.append((clean_surface(match.group(1)), clean_surface(match.group(2)), "explicit_is", 0.98))
    cleaned = []
    for acronym, canonical, source_type, confidence in candidates:
        if not acronym or not canonical or len(canonical) < 2 or len(canonical) > 120:
            continue
        if normalize_key(acronym) == normalize_key(canonical):
            continue
        cleaned.append((acronym, canonical, source_type, confidence))
    return cleaned


def extract_qa_acronym_pairs(question, extractive_answer, abstractive_answer):
    question = str(question or "").strip()
    extractive_answer = clean_surface(extractive_answer)
    abstractive_answer = clean_surface(abstractive_answer)

    pairs = []

    # =====================================================
    # Case 1:
    # "SHD là viết tắt của gì?"
    # "TLTK có nghĩa là gì?"
    # "SE là mã ... của khoa nào?"
    #
    # acronym nằm trong question
    # canonical nằm trong answer
    # =====================================================

    patterns_acronym_in_question = [
        (
            r"\b([A-ZĐ]{2,12})\s+là\s+viết\s+tắt\s+của\s+gì",
            0.99,
            "qa_definition"
        ),
        (
            r"\b([A-ZĐ]{2,12})\s+(?:có\s+)?nghĩa\s+là\s+gì",
            0.98,
            "qa_meaning"
        ),
        (
            r"\b([A-ZĐ]{2,12})\s+là\s+mã[^?]*?(?:của|cho)\s+.*?(?:nào|gì)",
            0.97,
            "qa_code_to_entity"
        ),
        (
            r"\b([A-ZĐ]{2,12})\s+là\s+mã[^?]*?khoa\s+nào",
            0.97,
            "qa_code_to_faculty"
        ),
        (
            r"khoa\s+nào[^?]*?\blà\s+([A-ZĐ]{2,12})",
            0.96,
            "qa_code_to_faculty_reverse"
        ),
    ]

    for pattern, confidence, source_type in patterns_acronym_in_question:
        match = re.search(pattern, question, flags=re.I)

        if not match:
            continue

        acronym = clean_surface(match.group(1)).upper()

        canonical = extractive_answer or abstractive_answer

        if canonical and acronym:
            pairs.append(
                (
                    acronym,
                    canonical,
                    source_type,
                    confidence
                )
            )

    # =====================================================
    # Case 2:
    # "Mã ký tự ... của khoa Công nghệ phần mềm là gì?"
    #
    # canonical nằm trong question
    # acronym nằm trong answer
    # =====================================================

    answer_candidate = extractive_answer

    if not is_code_like(answer_candidate):
        answer_candidate = abstractive_answer

    if is_code_like(answer_candidate):
        patterns_entity_in_question = [
            (
                r"mã(?:\s+ký\s+tự)?[^?]*?\bcủa\s+khoa\s+(.+?)\s+là\s+gì",
                0.97,
                "qa_entity_to_code"
            ),
            (
                r"mã(?:\s+ký\s+tự)?[^?]*?\bkhoa\s+(.+?)\s+là\s+gì",
                0.96,
                "qa_entity_to_code"
            ),
            (
                r"(.+?)\s+có\s+mã(?:\s+ký\s+tự)?\s+là\s+gì",
                0.95,
                "qa_entity_to_code"
            ),
        ]

        for pattern, confidence, source_type in patterns_entity_in_question:
            match = re.search(
                pattern,
                question,
                flags=re.I
            )

            if not match:
                continue

            canonical = clean_surface(
                match.group(1)
            )

            acronym = answer_candidate.strip().upper()

            if canonical and acronym:
                pairs.append(
                    (
                        acronym,
                        canonical,
                        source_type,
                        confidence
                    )
                )

    return pairs


def extract_exact_terms(text):
    text = unicodedata.normalize("NFC", str(text or ""))
    terms = []
    for match in STANDALONE_UPPER_PATTERN.finditer(text):
        terms.append((clean_surface(match.group(0)), "acronym_or_identifier"))
    for match in ALPHANUM_CODE_PATTERN.finditer(text):
        terms.append((clean_surface(match.group(0)), "alphanumeric_code"))
    for match in DOCUMENT_CODE_PATTERN.finditer(text):
        terms.append((clean_surface(match.group(0)), "document_code"))
    return terms

def add_acronym_pair_stat(acronym_pair_stats, acronym, canonical, source_type, confidence, row, row_id):
    acronym_key = normalize_key(acronym)
    canonical_key = normalize_key(canonical)

    if not acronym_key or not canonical_key:
        return

    if acronym_key == canonical_key:
        return

    pair_key = (acronym_key, canonical_key)
    stat = acronym_pair_stats[pair_key]

    stat["surface_forms"][acronym] += 1
    stat["canonical_forms"][canonical] += 1
    stat["source_types"][source_type] += 1
    stat["confidence_sum"] += confidence
    stat["support"] += 1
    stat["splits"][row["split"]] += 1

    if len(stat["examples"]) < 5:
        stat["examples"].append({
            "row": row_id,
            "question": row["question"],
            "extractive_answer": row["extractive answer"],
            "article": row["article"]
        })

def mine_lexical_and_acronyms(df):
    lexical_stats = defaultdict(lambda: {"surface_forms": Counter(), "types": Counter(), "question_count": 0, "context_count": 0, "answer_count": 0, "article_count": 0, "examples": []})
    acronym_pair_stats = defaultdict(lambda: {"surface_forms": Counter(), "canonical_forms": Counter(), "source_types": Counter(), "confidence_sum": 0.0, "support": 0, "splits": Counter(), "examples": []})
    fields = ["question", "context", "extractive answer", "abstractive answer", "article", "document"]

    fields = [
        "question",
        "context",
        "extractive answer",
        "abstractive answer",
        "article",
        "document"
    ]

    for _, row in df.iterrows():
        row_id = f"{row['split']}:{row['source_row']}"
        # ==================================================
        # A. Lexical terms
        # ==================================================
        for field in fields:
            text = row[field]
            for term, term_type in extract_exact_terms(text):
                key = normalize_key(term)
                if not key:
                    continue
                stat = lexical_stats[key]
                stat["surface_forms"][term] += 1
                stat["types"][term_type] += 1
                if field == "question":
                    stat["question_count"] += 1
                elif field == "context":
                    stat["context_count"] += 1
                elif field in {"extractive answer", "abstractive answer"}:
                    stat["answer_count"] += 1
                elif field == "article":
                    stat["article_count"] += 1
                if len(stat["examples"]) < 5:
                    stat["examples"].append({"row": row_id, "field": field, "question": row["question"]})

        # ==================================================
        # B. Explicit acronym extraction
        # ==================================================
        definition_text = "\n".join([row["context"], row["extractive answer"], row["article"]])
        # 1. Explicit acronym patterns
        explicit_pairs = extract_explicit_acronym_pairs(
            definition_text
        )

        for acronym, canonical, source_type, confidence in explicit_pairs:
            add_acronym_pair_stat(
                acronym_pair_stats,
                acronym,
                canonical,
                source_type,
                confidence,
                row,
                row_id
            )

        # ==================================================
        # C. QA-supervised acronym extraction
        # ==================================================
        qa_pairs = extract_qa_acronym_pairs(
            question=row["question"],
            extractive_answer=row["extractive answer"],
            abstractive_answer=row["abstractive answer"]
        )

        for acronym, canonical, source_type, confidence in qa_pairs:
            add_acronym_pair_stat(
                acronym_pair_stats,
                acronym,
                canonical,
                source_type,
                confidence,
                row,
                row_id
            )   

    lexical_rows = []
    for key, stat in lexical_stats.items():
        surface = stat["surface_forms"].most_common(1)[0][0]
        term_type = stat["types"].most_common(1)[0][0]
        total_count = sum(stat["surface_forms"].values())
        lexical_rows.append({
            "term": surface,
            "normalized_term": key,
            "term_type": term_type,
            "total_count": total_count,
            "question_count": stat["question_count"],
            "context_count": stat["context_count"],
            "answer_count": stat["answer_count"],
            "article_count": stat["article_count"],
            "exact_weight": 1.5 if term_type in {"acronym_or_identifier", "alphanumeric_code"} else 1.25,
            "examples_json": json.dumps(stat["examples"], ensure_ascii=False)
        })

    grouped = defaultdict(list)
    for (acronym_key, canonical_key), stat in acronym_pair_stats.items():
        grouped[acronym_key].append({
            "acronym": stat["surface_forms"].most_common(1)[0][0],
            "normalized_acronym": acronym_key,
            "canonical": stat["canonical_forms"].most_common(1)[0][0],
            "normalized_canonical": canonical_key,
            "support": stat["support"],
            "train_support": stat["splits"].get("train", 0),
            "val_support": stat["splits"].get("val", 0),
            "rule_confidence": round(stat["confidence_sum"] / max(1, stat["support"]), 4),
            "source_types": "|".join(source for source, _ in stat["source_types"].most_common()),
            "examples_json": json.dumps(stat["examples"], ensure_ascii=False)
        })

    acronym_rows = []
    for acronym_key, rows in grouped.items():
        rows.sort(key=lambda item: (item["support"], item["rule_confidence"]), reverse=True)
        total_support = sum(item["support"] for item in rows)
        for rank, row in enumerate(rows, start=1):
            dominance = row["support"] / max(1, total_support)
            ambiguous = len(rows) > 1 and dominance < 0.80
            row["canonical_rank"] = rank
            row["dominance"] = round(dominance, 4)
            row["ambiguous"] = ambiguous
            row["status"] = "review" if ambiguous or rank > 1 else "auto_approved"
            acronym_rows.append(row)

    lexical_df = pd.DataFrame(lexical_rows)
    acronym_df = pd.DataFrame(acronym_rows)
    if not lexical_df.empty:
        lexical_df = lexical_df.sort_values(["total_count", "question_count"], ascending=False)
    if not acronym_df.empty:
        acronym_df = acronym_df.sort_values(["normalized_acronym", "canonical_rank"])
    return lexical_df, acronym_df        

        

def centrality_score(canonical, extractive_answer, article, context_sentences):
    canonical_key = normalize_key(canonical)
    if canonical_key and canonical_key in normalize_key(extractive_answer):
        return 1.0
    if canonical_key and canonical_key in normalize_key(article):
        return 0.90
    if canonical_key and canonical_key in normalize_key(" ".join(context_sentences)):
        return 0.75
    return 0.55


def embed_phrases(model, phrases):
    if not phrases:
        return np.empty((0, 0), dtype=np.float32)
    return np.asarray(model.encode(phrases, batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)


def mine_aliases(df, model):
    pair_stats = defaultdict(lambda: {"similarities": [], "centralities": [], "splits": Counter(), "rows": set(), "examples": []})

    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        question = row["question"]
        context_sentences = choose_context_sentences(question, row["context"], row["extractive answer"])
        evidence_text = " . ".join([row["extractive answer"], row["article"]] + context_sentences)
        question_phrases = generate_content_ngrams(question, QUESTION_NGRAM_MAX)
        evidence_phrases = generate_content_ngrams(evidence_text, EVIDENCE_NGRAM_MAX)
        if not question_phrases or not evidence_phrases:
            continue

        q_embeddings = embed_phrases(model, question_phrases)
        e_embeddings = embed_phrases(model, evidence_phrases)
        if q_embeddings.size == 0 or e_embeddings.size == 0:
            continue

        similarities = q_embeddings @ e_embeddings.T
        row_candidates = []

        for q_index, alias in enumerate(question_phrases):
            for e_index in np.argsort(similarities[q_index])[::-1][:8]:
                canonical = evidence_phrases[int(e_index)]
                similarity = float(similarities[q_index, int(e_index)])
                if similarity < ALIAS_SIMILARITY_MIN or not valid_alias_pair(alias, canonical):
                    continue
                centrality = centrality_score(canonical, row["extractive answer"], row["article"], context_sentences)
                overlap = lexical_overlap_score(alias, canonical)
                local_score = similarity * 0.84 + centrality * 0.12 + (1.0 - overlap) * 0.04
                row_candidates.append({"alias": alias, "canonical": canonical, "similarity": similarity, "centrality": centrality, "local_score": local_score})

        row_candidates.sort(key=lambda item: item["local_score"], reverse=True)
        kept, seen_aliases = [], set()
        for candidate in row_candidates:
            alias_key = normalize_key(candidate["alias"])
            if alias_key in seen_aliases:
                continue
            kept.append(candidate)
            seen_aliases.add(alias_key)
            if len(kept) >= ALIAS_MAX_PER_ROW:
                break

        for candidate in kept:
            alias_key = normalize_key(candidate["alias"])
            canonical_key = normalize_key(candidate["canonical"])
            stat = pair_stats[(alias_key, canonical_key)]
            stat["similarities"].append(candidate["similarity"])
            stat["centralities"].append(candidate["centrality"])
            stat["splits"][row["split"]] += 1
            stat["rows"].add(f"{row['split']}:{row['source_row']}")
            if len(stat["examples"]) < 5:
                stat["examples"].append({"row": f"{row['split']}:{row['source_row']}", "question": question, "extractive_answer": row["extractive answer"], "article": row["article"]})

        if row_number % 25 == 0 or row_number == len(df):
            print(f"   Alias mining: {row_number}/{len(df)} rows")

    grouped = defaultdict(list)
    for (alias_key, canonical_key), stat in pair_stats.items():
        support = len(stat["rows"])
        avg_similarity = float(np.mean(stat["similarities"]))
        avg_centrality = float(np.mean(stat["centralities"]))
        support_bonus = min(0.07, 0.02 * max(0, support - 1))
        confidence = min(0.99, avg_similarity * 0.86 + avg_centrality * 0.08 + support_bonus)
        grouped[alias_key].append({
            "alias": alias_key.replace("_", " "),
            "normalized_alias": alias_key,
            "canonical": canonical_key.replace("_", " "),
            "normalized_canonical": canonical_key,
            "support": support,
            "train_support": stat["splits"].get("train", 0),
            "val_support": stat["splits"].get("val", 0),
            "avg_similarity": round(avg_similarity, 4),
            "avg_centrality": round(avg_centrality, 4),
            "confidence": round(confidence, 4),
            "examples_json": json.dumps(stat["examples"], ensure_ascii=False)
        })

    rows = []
    for alias_key, candidates in grouped.items():
        candidates.sort(key=lambda item: (item["confidence"], item["support"]), reverse=True)
        top_conf = candidates[0]["confidence"]
        second_conf = candidates[1]["confidence"] if len(candidates) > 1 else None
        ambiguous_group = second_conf is not None and abs(top_conf - second_conf) <= 0.05
        for rank, row in enumerate(candidates, start=1):
            row["canonical_rank"] = rank
            row["ambiguous"] = bool(ambiguous_group and rank <= 2)
            if row["ambiguous"]:
                row["status"] = "review"
            elif rank == 1 and row["confidence"] >= ALIAS_AUTO_THRESHOLD and row["support"] >= ALIAS_MIN_SUPPORT_AUTO:
                row["status"] = "auto_approved"
            elif row["confidence"] >= ALIAS_REVIEW_THRESHOLD:
                row["status"] = "review"
            else:
                row["status"] = "low_confidence"
            rows.append(row)

    alias_df = pd.DataFrame(rows)
    if not alias_df.empty:
        alias_df = alias_df.sort_values(["confidence", "support"], ascending=False)
    return alias_df


def build_lexical_json(lexical_df):
    output = {}
    for _, row in lexical_df.iterrows():
        output[row["normalized_term"]] = {
            "surface": row["term"],
            "type": row["term_type"],
            "total_count": int(row["total_count"]),
            "question_count": int(row["question_count"]),
            "context_count": int(row["context_count"]),
            "answer_count": int(row["answer_count"]),
            "exact_weight": float(row["exact_weight"])
        }
    return output


def build_acronym_json(acronym_df):
    output = {}
    if acronym_df.empty:
        return output
    for _, row in acronym_df[acronym_df["status"] == "auto_approved"].iterrows():
        output[row["acronym"]] = {
            "canonical": row["canonical"],
            "type": "acronym",
            "confidence": float(row["rule_confidence"]),
            "support": int(row["support"]),
            "train_support": int(row["train_support"]),
            "val_support": int(row["val_support"]),
            "source_types": row["source_types"]
        }
    return output


def build_alias_json(alias_df):
    output = {}
    if alias_df.empty:
        return output
    for _, row in alias_df[alias_df["status"] == "auto_approved"].iterrows():
        output[row["alias"]] = {
            "canonical": row["canonical"],
            "type": "domain_alias",
            "confidence": float(row["confidence"]),
            "support": int(row["support"]),
            "train_support": int(row["train_support"]),
            "val_support": int(row["val_support"])
        }
    return output


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def run(args):
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 78)
    print("UIT DOMAIN VOCABULARY MINER")
    print("=" * 78)
    print(f"Train : {args.train}")
    print(f"Val   : {args.val}")
    print(f"Output: {args.output_dir}")

    print("\n[1/4] Đọc train + val...")
    df = load_train_val(args.train, args.val)
    print(f"✅ Tổng số QA rows: {len(df)} | Train={(df['split'] == 'train').sum()} | Val={(df['split'] == 'val').sum()}")

    print("\n[2/4] Trích xuất exact lexical terms + explicit acronyms...")
    lexical_df, acronym_df = mine_lexical_and_acronyms(df)
    print(f"✅ Lexical candidates: {len(lexical_df)}")
    print(f"✅ Acronym mappings  : {len(acronym_df)}")

    print(f"\n[3/4] Mine domain aliases bằng embedding: {args.embedding_model}")
    model = SentenceTransformer(args.embedding_model, device=args.device)
    alias_df = mine_aliases(df, model)
    print(f"✅ Alias candidates: {len(alias_df)}")

    lexical_candidates_path = os.path.join(args.output_dir, "lexical_candidates.csv")
    acronym_candidates_path = os.path.join(args.output_dir, "acronym_candidates.csv")
    alias_candidates_path = os.path.join(args.output_dir, "alias_candidates.csv")
    lexical_df.to_csv(lexical_candidates_path, index=False, encoding="utf-8-sig")
    acronym_df.to_csv(acronym_candidates_path, index=False, encoding="utf-8-sig")
    alias_df.to_csv(alias_candidates_path, index=False, encoding="utf-8-sig")

    print("\n[4/4] Compile JSON production...")
    lexical_json_path = os.path.join(args.output_dir, "lexical_terms.json")
    acronym_json_path = os.path.join(args.output_dir, "acronyms.json")
    alias_json_path = os.path.join(args.output_dir, "aliases.json")
    save_json(build_lexical_json(lexical_df), lexical_json_path)
    save_json(build_acronym_json(acronym_df), acronym_json_path)
    save_json(build_alias_json(alias_df), alias_json_path)

    report = {
        "train_path": os.path.abspath(args.train),
        "val_path": os.path.abspath(args.val),
        "embedding_model": args.embedding_model,
        "device": args.device,
        "rows": int(len(df)),
        "train_rows": int((df["split"] == "train").sum()),
        "val_rows": int((df["split"] == "val").sum()),
        "lexical_candidates": int(len(lexical_df)),
        "acronym_candidates": int(len(acronym_df)),
        "acronyms_auto_approved": int((acronym_df["status"] == "auto_approved").sum()) if not acronym_df.empty else 0,
        "alias_candidates": int(len(alias_df)),
        "aliases_auto_approved": int((alias_df["status"] == "auto_approved").sum()) if not alias_df.empty else 0,
        "aliases_review": int((alias_df["status"] == "review").sum()) if not alias_df.empty else 0,
        "aliases_low_confidence": int((alias_df["status"] == "low_confidence").sum()) if not alias_df.empty else 0,
        "thresholds": {
            "alias_similarity_min": ALIAS_SIMILARITY_MIN,
            "alias_review_threshold": ALIAS_REVIEW_THRESHOLD,
            "alias_auto_threshold": ALIAS_AUTO_THRESHOLD,
            "alias_min_support_auto": ALIAS_MIN_SUPPORT_AUTO
        }
    }
    report_path = os.path.join(args.output_dir, "mining_report.json")
    save_json(report, report_path)

    print("\n" + "=" * 78)
    print("HOÀN TẤT")
    print("=" * 78)
    print(f"Lexical candidates : {lexical_candidates_path}")
    print(f"Acronym candidates : {acronym_candidates_path}")
    print(f"Alias candidates   : {alias_candidates_path}")
    print(f"Lexical JSON       : {lexical_json_path}")
    print(f"Acronyms JSON      : {acronym_json_path}")
    print(f"Aliases JSON       : {alias_json_path}")
    print(f"Mining report      : {report_path}")
    print("\nLưu ý: aliases.json chỉ chứa mapping rất chắc; các mapping cần xem lại vẫn nằm trong alias_candidates.csv.")


def parse_args():
    parser = argparse.ArgumentParser(description="Mine exact lexical terms, acronyms và domain aliases từ UIT train + val QA.")
    parser.add_argument("--train", default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val", default=DEFAULT_VAL_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
