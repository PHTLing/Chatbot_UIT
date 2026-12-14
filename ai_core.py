import json
import os
import re
import warnings
from collections import defaultdict
import time
import numpy as np
from pydantic import aliases
import torch
import unicodedata
from pathlib import Path
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from rank_bm25 import BM25Okapi
from pyvi import ViTokenizer

import ollama


warnings.filterwarnings("ignore")


# ============================================================
# CẤU HÌNH
# ============================================================

EMBEDDING_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
RERANK_MODEL_NAME = "itdainb/PhoRanker"
OLLAMA_MODEL_NAME = "qwen3:4b-instruct"


BASE_DIR = Path(__file__).resolve().parent

VOCAB_DIR = BASE_DIR / "resources" / "mined_vocabulary_final"
ACRONYM_PATH = VOCAB_DIR / "acronyms.json"
ALIAS_PATH = VOCAB_DIR / "aliases.json"

DB_PATH = BASE_DIR /"uit_faiss_index"
PARENT_STORE_PATH = BASE_DIR / "parent_store.json"

NORMALIZE_EMBEDDINGS = True

DENSE_TOP_K = 50
BM25_TOP_K = 50
RRF_TOP_K = 30
RRF_K = 60
RERANK_TOP_K = 8
RERANK_CANDIDATE_TOP_K = 24

RERANK_BATCH_SIZE = 8
RERANK_SAFE_MAX_TOKENS = 240
RERANK_QUERY_MAX_TOKENS = 80

MAX_PARENTS = 3
MAX_PARENT_CHARS = 4000
MAX_CONTEXT_CHARS = 8000

ORIGINAL_QUERY_WEIGHT = 1.0
REWRITTEN_QUERY_WEIGHT = 0.80
EXACT_MATCH_WEIGHT = 0.90

OLLAMA_TEMPERATURE = 0.1
OLLAMA_NUM_CTX = 4096
OLLAMA_TIMEOUT_SECONDS = 180

DEBUG_STAGE_LOG = True
DEBUG_RESULT = True
DEBUG_SHOW_RETRIEVAL_TEXT = True
DEBUG_SHOW_FINAL_CONTEXT = True

STOP_WORDS = {
    "là", "của", "và", "các", "những", "cho", "trong", "về", "việc",
    "được", "bị", "có", "một", "khi", "thì", "theo", "với",
    "tại", "này", "đó", "như", "đến", "từ", "hay"
}
# ============================================================
# FLAG baseline
# ============================================================
ENABLE_EXACT_ACRONYM = False
ENABLE_ACRONYM_EXPANSION = True
ENABLE_ALIAS_EXPANSION = False

EXACT_ACRONYM_TOP_K = 20
MAX_ACRONYMS_PER_QUERY = 4
MAX_ALIASES_PER_QUERY = 4

ORIGINAL_QUERY_WEIGHT = 1.0
REWRITTEN_QUERY_WEIGHT = 0.70

EXACT_ACRONYM_WEIGHT = 1.5
ACRONYM_QUERY_WEIGHT = 1.0
ALIAS_QUERY_WEIGHT = 0.75

# Baseline A: chỉ dùng dense + bm25 + rrf => cả 3 cờ đều false
# Baseline B. + Exact Acronym
# Baseline C. + Acronym Expansion
# Baseline D. + Domain Alias Expansion
# ============================================================
# KHỞI TẠO MODEL + DATABASE
# ============================================================

def resolve_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = resolve_device()

print("=" * 72)
print("UIT REGULATION RAG - AI CORE V3")
print("=" * 72)
print(f"🖥️  Device          : {DEVICE}")
print(f"🤖 Embedding model : {EMBEDDING_MODEL_NAME}")
print(f"🔁 Reranker model  : {RERANK_MODEL_NAME}")
print(f"🗃️  FAISS DB        : {DB_PATH}")
print(f"🧱 Parent Store    : {PARENT_STORE_PATH}")


if not os.path.isdir(DB_PATH):
    raise FileNotFoundError(f"Không tìm thấy FAISS database: {DB_PATH}")

if not os.path.isfile(PARENT_STORE_PATH):
    raise FileNotFoundError(f"Không tìm thấy Parent Store: {PARENT_STORE_PATH}")


EMBEDDINGS = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": NORMALIZE_EMBEDDINGS},
    show_progress=False
)

DB = FAISS.load_local(
    DB_PATH,
    EMBEDDINGS,
    allow_dangerous_deserialization=True,
    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
)

RERANK_MODEL = CrossEncoder(RERANK_MODEL_NAME, max_length=256, device=DEVICE)


with open(PARENT_STORE_PATH, "r", encoding="utf-8") as f:
    _parent_payload = json.load(f)

PARENT_STORE = _parent_payload.get("parents", _parent_payload)

if not isinstance(PARENT_STORE, dict):
    raise ValueError("Parent Store không đúng định dạng: trường 'parents' phải là dictionary.")


# ============================================================
# KHỞI TẠO CORPUS BM25
# ============================================================
def get_all_documents_from_faiss():
    documents = []

    for index_position in range(DB.index.ntotal):
        docstore_id = DB.index_to_docstore_id.get(index_position)

        if docstore_id is None:
            continue

        doc = DB.docstore.search(docstore_id)

        if isinstance(doc, Document):
            documents.append(doc)

    return documents

def segment_vietnamese(text):
    text = (text or "").strip().lower()

    if not text:
        return ""

    try:
        return ViTokenizer.tokenize(text)
    except Exception:
        return text

def tokenize_for_bm25(text, remove_stop_words=True):
    segmented = segment_vietnamese(text)
    tokens = [token for token in segmented.split() if token.strip()]

    if remove_stop_words:
        filtered = [token for token in tokens if token not in STOP_WORDS]
        if filtered:
            return filtered

    return tokens


print("🔍 Đang khởi tạo BM25 từ child retrieval_text...")

ALL_DOCS = get_all_documents_from_faiss()

if not ALL_DOCS:
    raise ValueError("FAISS database không chứa Document hợp lệ.")

TOKENIZED_CORPUS = [tokenize_for_bm25(doc.page_content, remove_stop_words=False) for doc in ALL_DOCS]
BM25 = BM25Okapi(TOKENIZED_CORPUS)

print(f"✅ Child documents : {len(ALL_DOCS)}")
print(f"✅ Parent documents: {len(PARENT_STORE)}")


# ============================================================
# UTILITIES
# ============================================================

def clone_document(doc, extra_metadata=None):
    metadata = dict(doc.metadata or {})

    if extra_metadata:
        metadata.update(extra_metadata)

    return Document(page_content=doc.page_content, metadata=metadata)

def get_chunk_id(doc):
    chunk_id = (doc.metadata or {}).get("chunk_id")

    if chunk_id:
        return str(chunk_id)

    return f"fallback::{hash(doc.page_content)}"

def normalize_reference_value(value):
    if value is None:
        return None

    return re.sub(r"\s+", "", str(value)).lower()

def normalize_query_text(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)

    replacements = {
        r"\bko\b": "không",
        r"\bkhong\b": "không",
    }

    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)

    return text

def replace_vocab_term(query, term, canonical):
    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"

    return re.sub(
        pattern,
        canonical,
        query,
        count=1,
        flags=re.I
    )
# ============================================================
# KHỞI TẠO ALIAS + ACRONYM
# ============================================================
def load_json_resource(path):
    if not path.exists():
        print(f"⚠️ Không tìm thấy vocabulary: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

ACRONYMS_RAW = load_json_resource(ACRONYM_PATH)
ALIASES_RAW = load_json_resource(ALIAS_PATH)

ACRONYM_LOOKUP = {
    normalize_query_text(term): {
        **info,
        "surface": term
    }
    for term, info in ACRONYMS_RAW.items()
}

ALIAS_LOOKUP = {
    normalize_query_text(term): {
        **info,
        "surface": term
    }
    for term, info in ALIASES_RAW.items()
}

print(f"🔤 Acronyms loaded: {len(ACRONYM_LOOKUP)}")
print(f"🧩 Aliases loaded : {len(ALIAS_LOOKUP)}")

def find_vocab_matches(query, lookup):
    query_n = normalize_query_text(query)
    matches = []

    for term, info in lookup.items():
        pattern = rf"(?<!\w){re.escape(term)}(?!\w)"

        if not re.search(pattern, query_n, flags=re.I):
            continue

        matches.append({
            "term": term,
            "surface": info.get("surface", term),
            "canonical": info.get("canonical"),
            "confidence": float(info.get("confidence", 1.0))
        })

    matches.sort(key=lambda item: len(item["term"]), reverse=True)

    return matches

def analyze_retrieval_query(query):
    query_n = normalize_query_text(query)

    return {
        "normalized_query": query_n,
        "acronyms": find_vocab_matches(query_n, ACRONYM_LOOKUP),
        "aliases": find_vocab_matches(query_n, ALIAS_LOOKUP),
        "is_short_query": len(query_n.split()) <= 5
    }

def analyze_legal_query(query):
    query = query or ""

    article_match = re.search(r"\bđiều\s+(\d+[a-zA-Z]?)\b", query, re.I)
    clause_match = re.search(r"\bkhoản\s+(\d+)\b", query, re.I)
    point_match = re.search(r"\bđiểm\s+([a-zA-ZđĐ])\b", query, re.I)
    doc_number_match = re.search(r"\b(\d+\s*/\s*[A-ZĐ0-9.\-]+(?:-[A-ZĐ0-9.\-]+)*)\b", query.upper())

    return {
        "article_number": article_match.group(1) if article_match else None,
        "clause_number": clause_match.group(1) if clause_match else None,
        "point_label": point_match.group(1).lower() if point_match else None,
        "doc_number": re.sub(r"\s+", "", doc_number_match.group(1)) if doc_number_match else None
    }

def metadata_matches_legal_refs(doc, refs):
    metadata = doc.metadata or {}

    for key in ["article_number", "clause_number", "point_label", "doc_number"]:
        expected = refs.get(key)

        if expected is None:
            continue

        actual = metadata.get(key)

        if normalize_reference_value(actual) != normalize_reference_value(expected):
            return False

    return any(value is not None for value in refs.values())

def get_exact_metadata_matches(refs, limit=50):
    if not any(value is not None for value in refs.values()):
        return []

    matches = []

    for doc in ALL_DOCS:
        if metadata_matches_legal_refs(doc, refs):
            matches.append(doc)

        if len(matches) >= limit:
            break

    return matches

def legal_boost_multiplier(doc, refs):
    metadata = doc.metadata or {}
    multiplier = 1.0

    if refs.get("doc_number") and normalize_reference_value(metadata.get("doc_number")) == normalize_reference_value(refs["doc_number"]):
        multiplier *= 1.70

    if refs.get("article_number") and normalize_reference_value(metadata.get("article_number")) == normalize_reference_value(refs["article_number"]):
        multiplier *= 1.50

    if refs.get("clause_number") and normalize_reference_value(metadata.get("clause_number")) == normalize_reference_value(refs["clause_number"]):
        multiplier *= 1.25

    if refs.get("point_label") and normalize_reference_value(metadata.get("point_label")) == normalize_reference_value(refs["point_label"]):
        multiplier *= 1.15

    return multiplier

def clean_llm_text(text):
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    return text.strip()

def stage_log(message):
    if DEBUG_STAGE_LOG:
        print(message, flush=True)

def build_ollama_client():
    try:
        return ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)
    except TypeError:
        return ollama.Client()


OLLAMA_CLIENT = build_ollama_client()


def prepare_rerank_pair(query, document):
    segmented_query = segment_vietnamese(query)
    segmented_document = segment_vietnamese(document)
    tokenizer = RERANK_MODEL.tokenizer

    query_ids = tokenizer.encode(segmented_query, add_special_tokens=False)

    if len(query_ids) > RERANK_QUERY_MAX_TOKENS:
        query_ids = query_ids[:RERANK_QUERY_MAX_TOKENS]
        segmented_query = tokenizer.decode(query_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    document_budget = max(32, RERANK_SAFE_MAX_TOKENS - len(query_ids) - special_tokens)

    document_ids = tokenizer.encode(segmented_document, add_special_tokens=False)

    if len(document_ids) > document_budget:
        document_ids = document_ids[:document_budget]
        segmented_document = tokenizer.decode(document_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    return [segmented_query, segmented_document]

# ============================================================
# DENSE + BM25 + RRF
# ============================================================
def add_query_variant(variants, query, weight, source):
    query = normalize_query_text(query)

    if not query:
        return

    for existing in variants:
        if existing["query"] == query:
            # Không cộng cùng một query hai lần.
            # Chỉ giữ weight mạnh nhất.
            existing["weight"] = max(
                existing["weight"],
                weight
            )

            if source not in existing["sources"]:
                existing["sources"].append(source)

            return

    variants.append({
        "query": query,
        "weight": weight,
        "sources": [source]
    })

def dense_search(query, top_k=DENSE_TOP_K):
    return DB.similarity_search_with_score(query, k=top_k)

def bm25_search(query, top_k=BM25_TOP_K):
    query_tokens = tokenize_for_bm25(query, remove_stop_words=True)

    if not query_tokens:
        return []

    scores = BM25.get_scores(query_tokens)

    if len(scores) == 0:
        return []

    top_k = min(top_k, len(scores))
    top_indices = np.argsort(scores)[-top_k:][::-1]

    return [(ALL_DOCS[index], float(scores[index])) for index in top_indices]

def exact_acronym_search(match, top_k=20):
    surface = str(match.get("surface", "")).strip()

    if not surface:
        return []

    # Acronym được human-reviewed nên ta tìm đúng
    # surface form thay vì lowercase normalized form.
    pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)")

    results = []

    for doc in ALL_DOCS:
        metadata = doc.metadata or {}

        content = str(metadata.get("content", "") or "")
        retrieval_text = str(doc.page_content or "")
        content_count = len(pattern.findall(content))
        retrieval_count = len(pattern.findall(retrieval_text))

        if content_count == 0 and retrieval_count == 0:
            continue

        exact_score = 2.0 * content_count + retrieval_count
        results.append((doc, exact_score))

    results.sort(key=lambda item: item[1], reverse=True)

    return results[:top_k]


def reciprocal_rank_fusion(query_variants, refs, query_analysis=None, top_k=RRF_TOP_K):
    candidates = {}
    query_analysis = query_analysis or {
        "acronyms": [],
        "aliases": []
    }
    # =====================================================
    # Candidate initializer
    # =====================================================
    def ensure_candidate(doc):
        chunk_id = get_chunk_id(doc)
        if chunk_id not in candidates:
            candidates[chunk_id] = {
                "doc": doc,
                "rrf_score": 0.0,

                "dense_best_rank": None,
                "bm25_best_rank": None,

                "exact_acronym_best_rank": None,
                "exact_metadata_best_rank": None,

                "exact_acronym_match": False,
                "exact_metadata_match": False,

                "matched_queries": [],
                "retrieval_sources": []
            }
        return candidates[chunk_id]

    # =====================================================
    # Generic RRF contribution
    # =====================================================
    def add_rrf(doc, rank, weight, source, query=None):
        candidate = ensure_candidate(doc)
        contribution = (
            weight / (RRF_K + rank)
        )
        candidate["rrf_score"] += contribution

        candidate["retrieval_sources"].append({
            "source": source,
            "rank": rank,
            "weight": float(weight),
            "contribution": float(contribution),
            "query": query
        })
        # -------------------------------------------------
        # Dense
        # -------------------------------------------------
        if source.startswith("dense:"):
            if (
                candidate["dense_best_rank"] is None
                or rank < candidate["dense_best_rank"]
            ):
                candidate["dense_best_rank"] = rank
        # -------------------------------------------------
        # BM25
        # -------------------------------------------------
        elif source.startswith("bm25:"):
            if (
                candidate["bm25_best_rank"] is None
                or rank < candidate["bm25_best_rank"]
            ):
                candidate["bm25_best_rank"] = rank
        # -------------------------------------------------
        # Exact acronym
        # -------------------------------------------------
        elif source.startswith("exact_acronym:"):
            candidate["exact_acronym_match"] = True
            if (
                candidate["exact_acronym_best_rank"] is None
                or rank < candidate["exact_acronym_best_rank"]
            ):
                candidate["exact_acronym_best_rank"] = rank
        # -------------------------------------------------
        # Exact legal metadata
        # -------------------------------------------------
        elif source == "exact_metadata":
            candidate["exact_metadata_match"] = True
            if (
                candidate["exact_metadata_best_rank"] is None
                or rank < candidate["exact_metadata_best_rank"]
            ):
                candidate["exact_metadata_best_rank"] = rank
        if query:
            candidate["matched_queries"].append(query)

    # =====================================================
    # 1. Dense + BM25 over all query variants
    # =====================================================
    for variant in query_variants:
        query = variant["query"]
        weight = float(variant.get("weight", 1.0))
        sources = variant.get("sources", ["unknown"])
        variant_source = "+".join(sources)
        if not query.strip():
            continue

        dense_results = dense_search(query, DENSE_TOP_K)
        bm25_results = bm25_search(query, BM25_TOP_K)
        for rank, (doc, _) in enumerate(
            dense_results,
            start=1
        ):
            add_rrf(doc=doc, rank=rank, weight=weight, source=f"dense:{variant_source}", query=query)
        for rank, (doc, _) in enumerate(
            bm25_results,
            start=1
        ):
            add_rrf(doc=doc, rank=rank, weight=weight, source=f"bm25:{variant_source}", query=query)

    # =====================================================
    # 2. Exact approved acronym retrieval
    #
    # Chỉ chạy acronym detect từ ORIGINAL QUERY,
    # không detect lại trên expanded variants.
    # =====================================================

    if ENABLE_EXACT_ACRONYM:
        acronym_matches = query_analysis.get(
            "acronyms",
            []
        )[:MAX_ACRONYMS_PER_QUERY]

        for match in acronym_matches:
            exact_results = exact_acronym_search(match, top_k=EXACT_ACRONYM_TOP_K)
            confidence = float(match.get("confidence", 1.0))
            exact_weight = EXACT_ACRONYM_WEIGHT * confidence
            surface = match.get("surface", match.get("term", ""))

            for rank, (doc, _) in enumerate(
                exact_results,
                start=1
            ):
                add_rrf(doc=doc, rank=rank, weight=exact_weight, source=f"exact_acronym:{surface}", query=surface)

    # =====================================================
    # 3. Exact legal metadata
    #
    # Đây là branch CŨ của bạn:
    # Điều, Khoản, số hiệu văn bản...
    #
    # HOÀN TOÀN KHÁC exact acronym.
    # =====================================================

    metadata_results = get_exact_metadata_matches(refs, limit=max(DENSE_TOP_K, BM25_TOP_K))

    for rank, doc in enumerate(
        metadata_results,
        start=1
    ):
        add_rrf(doc=doc, rank=rank, weight=EXACT_MATCH_WEIGHT, source="exact_metadata", query=None)

    # =====================================================
    # 4. Legal boost
    # =====================================================

    fused = []

    for candidate in candidates.values():
        boost = legal_boost_multiplier(candidate["doc"], refs)
        candidate["legal_boost"] = boost
        candidate["final_retrieval_score"] = candidate["rrf_score"] * boost

        fused.append(candidate)

    # =====================================================
    # 5. Sort
    # =====================================================

    fused.sort(
        key=lambda item:
            item["final_retrieval_score"],
        reverse=True
    )

    # =====================================================
    # 6. Return Documents + debug metadata
    # =====================================================

    results = []

    for item in fused[:top_k]:
        unique_matched_queries = list(dict.fromkeys(item["matched_queries"]))

        debug_metadata = {
            "_rrf_score":
                float(item["rrf_score"]),

            "_retrieval_score":
                float(
                    item[
                        "final_retrieval_score"
                    ]
                ),

            "_legal_boost":
                float(
                    item["legal_boost"]
                ),

            "_dense_rank":
                item["dense_best_rank"],

            "_bm25_rank":
                item["bm25_best_rank"],

            "_exact_acronym_rank":
                item[
                    "exact_acronym_best_rank"
                ],

            "_exact_metadata_rank":
                item[
                    "exact_metadata_best_rank"
                ],

            "_exact_acronym_match":
                item[
                    "exact_acronym_match"
                ],

            "_exact_metadata_match":
                item[
                    "exact_metadata_match"
                ],

            "_matched_query_count":
                len(
                    unique_matched_queries
                ),

            "_matched_queries":
                unique_matched_queries,

            "_retrieval_sources":
                item[
                    "retrieval_sources"
                ]
        }

        results.append(
            (
                clone_document(item["doc"], debug_metadata),
                float(item["final_retrieval_score"])
            )
        )

    return results


def query_uit_regulations(query_text, k=RRF_TOP_K, alternate_queries=None):
    query_text = normalize_query_text(query_text)

    if not query_text:
        return []

    # =====================================================
    # Analyze ORIGINAL QUERY only
    # =====================================================

    analysis = analyze_retrieval_query(query_text)

    query_variants = []

    # =====================================================
    # 1. Original query
    # =====================================================

    add_query_variant(query_variants, query=query_text, weight=ORIGINAL_QUERY_WEIGHT, source="original")

    # =====================================================
    # 2. History / LLM rewritten query
    # =====================================================

    for alternate in alternate_queries or []:
        add_query_variant(query_variants, query=alternate, weight=REWRITTEN_QUERY_WEIGHT, source="rewrite")

    # =====================================================
    # 3. Acronym Expansion
    #
    # SE là gì?
    # →
    # Khoa Công nghệ phần mềm là gì?
    # =====================================================

    if ENABLE_ACRONYM_EXPANSION:
        for match in analysis.get("acronyms", [])[:MAX_ACRONYMS_PER_QUERY]:

            canonical = str(match.get("canonical", "")).strip()

            if not canonical:
                continue

            expanded_query = replace_vocab_term(query_text, match["term"], canonical)

            confidence = float(match.get("confidence", 1.0))

            add_query_variant(query_variants, query=expanded_query, weight=ACRONYM_QUERY_WEIGHT * confidence, source=f"acronym:{match.get('surface', match['term'])}")

    # =====================================================
    # 4. Domain Alias Expansion
    # =====================================================

    if ENABLE_ALIAS_EXPANSION:
        for match in analysis.get("aliases", [])[:MAX_ALIASES_PER_QUERY]:

            canonical = str(match.get("canonical", "")).strip()

            if not canonical:
                continue

            expanded_query = replace_vocab_term(query_text, match["term"], canonical)

            confidence = float(match.get("confidence", 1.0))

            add_query_variant(query_variants, query=expanded_query, weight=ALIAS_QUERY_WEIGHT * confidence, source=f"alias:{match.get('surface', match['term'])}")

    # =====================================================
    # 5. Legal references
    # =====================================================

    refs = analyze_legal_query(query_text)

    # =====================================================
    # 6. RRF
    # =====================================================

    return reciprocal_rank_fusion(query_variants=query_variants, refs=refs, query_analysis=analysis, top_k=k)


# ============================================================
# PHORANKER
# ============================================================

def rerank_documents(query, retrieved_docs, top_k=RERANK_TOP_K):
    if not retrieved_docs:
        return []

    candidates = retrieved_docs[:RERANK_CANDIDATE_TOP_K]
    stage_log(f"🔁 PhoRanker: rerank {len(candidates)} candidates...")

    started_at = time.perf_counter()
    pairs = [prepare_rerank_pair(query, doc.page_content) for doc, _ in candidates]

    try:
        with torch.inference_mode():
            cross_scores = RERANK_MODEL.predict(pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False)
        cross_scores = np.asarray(cross_scores).reshape(-1)
    except Exception as exc:
        stage_log(f"⚠️ PhoRanker lỗi: {exc}. Fallback về thứ hạng RRF.")
        return candidates[:top_k]

    scored_docs = []

    for index, (doc, retrieval_score) in enumerate(candidates):
        rerank_score = float(cross_scores[index])
        reranked_doc = clone_document(doc, {"_rerank_score": rerank_score, "_pre_rerank_score": float(retrieval_score)})
        scored_docs.append((reranked_doc, rerank_score))

    scored_docs.sort(key=lambda item: item[1], reverse=True)
    stage_log(f"✅ PhoRanker xong trong {time.perf_counter() - started_at:.2f}s.")

    return scored_docs[:top_k]


# ============================================================
# QUERY REWRITE
# ============================================================

def rewrite_query_with_history(user_query, chat_history):
    user_query = (user_query or "").strip()

    if not chat_history:
        return user_query

    valid_history = []

    for message in chat_history[-4:]:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()

        if role and content:
            valid_history.append(f"{role}: {content}")

    if not valid_history:
        return user_query

    history_context = "\n".join(valid_history)

    prompt = (
        "Bạn đang chuẩn hóa câu hỏi để tìm kiếm trong kho quy định đào tạo của UIT.\n"
        "Dựa vào lịch sử hội thoại, hãy viết lại CÂU HỎI MỚI thành một câu độc lập, đầy đủ ngữ cảnh.\n"
        "Không tự thêm điều kiện, số Điều, số Khoản, số liệu hoặc nội dung mà lịch sử không cung cấp.\n"
        "Nếu câu hỏi mới đã độc lập thì giữ nguyên.\n"
        "Chỉ trả về đúng một câu hỏi, không giải thích.\n\n"
        f"Lịch sử:\n{history_context}\n\n"
        f"Câu hỏi mới: {user_query}"
    )

    try:
        response = OLLAMA_CLIENT.chat(model=OLLAMA_MODEL_NAME, messages=[{"role": "user", "content": prompt}], think=False, options={"temperature": 0.0})
        print("Load:", response.get("load_duration"))
        print("Prompt tokens:", response.get("prompt_eval_count"))
        print("Prompt eval:", response.get("prompt_eval_duration"))
        print("Output tokens:", response.get("eval_count"))
        print("Generation:", response.get("eval_duration"))
        rewritten = clean_llm_text(response["message"]["content"])

        if not rewritten:
            return user_query

        return rewritten
    except Exception:
        return user_query

def retrieve_for_chat(user_query, chat_history=None, retrieval_top_k=RRF_TOP_K, rerank_top_k=RERANK_TOP_K):
    total_started_at = time.perf_counter()
    rewritten_query = rewrite_query_with_history(user_query, chat_history or [])

    alternate_queries = []

    if rewritten_query.strip().lower() != user_query.strip().lower():
        alternate_queries.append(rewritten_query)
        stage_log(f"✍️ Query rewrite: {rewritten_query}")

    stage_log("🔎 Dense + BM25 + RRF...")
    retrieval_started_at = time.perf_counter()
    retrieved = query_uit_regulations(user_query, k=retrieval_top_k, alternate_queries=alternate_queries)
    stage_log(f"✅ Retrieval: {len(retrieved)} candidates trong {time.perf_counter() - retrieval_started_at:.2f}s.")

    reranked = rerank_documents(rewritten_query if alternate_queries else user_query, retrieved, top_k=rerank_top_k)
    stage_log(f"✅ Tổng retrieval + rerank: {time.perf_counter() - total_started_at:.2f}s.")

    return reranked, rewritten_query


# ============================================================
# PARENT EXPANSION
# ============================================================

def focus_parent_content(parent_content, child_contents, max_chars=MAX_PARENT_CHARS):
    parent_content = (parent_content or "").strip()

    if len(parent_content) <= max_chars:
        return parent_content

    anchor_position = -1

    for child_content in child_contents:
        child_content = (child_content or "").strip()

        if not child_content:
            continue

        anchor = child_content[:250]
        anchor_position = parent_content.find(anchor)

        if anchor_position >= 0:
            break

    if anchor_position < 0:
        return parent_content[:max_chars].rstrip() + "\n[...]"

    before = max_chars // 3
    start = max(0, anchor_position - before)
    end = min(len(parent_content), start + max_chars)

    if end - start < max_chars:
        start = max(0, end - max_chars)

    snippet = parent_content[start:end].strip()

    if start > 0:
        snippet = "[...]\n" + snippet

    if end < len(parent_content):
        snippet += "\n[...]"

    return snippet

def expand_parent_documents(reranked_docs, max_parents=MAX_PARENTS):
    grouped = defaultdict(lambda: {"children": [], "best_score": -float("inf")})

    for doc, score in reranked_docs:
        parent_id = (doc.metadata or {}).get("parent_id")

        if not parent_id:
            parent_id = f"missing::{get_chunk_id(doc)}"

        grouped[parent_id]["children"].append((doc, float(score)))
        grouped[parent_id]["best_score"] = max(grouped[parent_id]["best_score"], float(score))

    parent_candidates = []

    for parent_id, info in grouped.items():
        children = sorted(info["children"], key=lambda item: item[1], reverse=True)
        best_child = children[0][0]
        hit_count = len(children)

        parent = PARENT_STORE.get(parent_id)

        if parent is None:
            parent = {
                "parent_id": parent_id,
                "parent_type": "fallback_child",
                "content": best_child.metadata.get("content", best_child.page_content),
                "chapter_number": best_child.metadata.get("chapter_number"),
                "chapter_title": best_child.metadata.get("chapter_title"),
                "article_number": best_child.metadata.get("article_number"),
                "article_title": best_child.metadata.get("article_title"),
                "page_start": best_child.metadata.get("page"),
                "page_end": best_child.metadata.get("page"),
                "tables": [],
                "document_metadata": best_child.metadata
            }

        document_metadata = parent.get("document_metadata", {}) or {}

        child_contents = [
            child.metadata.get("content", "")
            for child, _ in children
            if child.metadata.get("content")
        ]

        focused_content = focus_parent_content(parent.get("content", ""), child_contents, MAX_PARENT_CHARS)

        parent_candidates.append(
            {
                "parent_id": parent_id,
                "parent": parent,
                "focused_content": focused_content,
                "best_rerank_score": info["best_score"],
                "hit_count": hit_count,
                "best_child": best_child,
                "document_metadata": document_metadata
            }
        )

    parent_candidates.sort(key=lambda item: (item["best_rerank_score"], item["hit_count"]), reverse=True)

    return parent_candidates[:max_parents]

# ============================================================
# CONTEXT + GENERATION
# ============================================================

def format_source_header(parent_candidate, source_index):
    parent = parent_candidate["parent"]
    document_metadata = parent_candidate["document_metadata"]
    best_child = parent_candidate["best_child"]

    document_title = document_metadata.get("document_title") or best_child.metadata.get("document_title") or "Quy định đào tạo UIT"
    doc_number = document_metadata.get("doc_number") or best_child.metadata.get("doc_number")
    chapter_number = parent.get("chapter_number")
    chapter_title = parent.get("chapter_title")
    article_number = parent.get("article_number")
    article_title = parent.get("article_title")
    page_start = parent.get("page_start")
    page_end = parent.get("page_end")

    source_parts = [f"Nguồn {source_index}", f"Văn bản: {document_title}"]

    if doc_number:
        source_parts.append(f"Số hiệu: {doc_number}")

    if chapter_number is not None:
        chapter_text = f"Chương {chapter_number}"

        if chapter_title:
            chapter_text += f". {chapter_title}"

        source_parts.append(chapter_text)

    if article_number is not None:
        article_text = f"Điều {article_number}"

        if article_title:
            article_text += f". {article_title}"

        source_parts.append(article_text)

    if page_start is not None:
        if page_end is not None and page_end != page_start:
            source_parts.append(f"Trang: {page_start}-{page_end}")
        else:
            source_parts.append(f"Trang: {page_start}")

    return "[" + " | ".join(source_parts) + "]"

def build_generation_context(reranked_docs, max_parents=MAX_PARENTS, max_context_chars=MAX_CONTEXT_CHARS):
    parents = expand_parent_documents(reranked_docs, max_parents=max_parents)

    context_blocks = []
    total_chars = 0

    for index, parent_candidate in enumerate(parents, start=1):
        header = format_source_header(parent_candidate, index)
        content = parent_candidate["focused_content"].strip()

        if not content:
            continue

        block = f"{header}\n{content}"

        remaining = max_context_chars - total_chars

        if remaining <= 0:
            break

        if len(block) > remaining:
            block = block[:remaining].rstrip() + "\n[...]"

        context_blocks.append(block)
        total_chars += len(block)

    return "\n\n".join(context_blocks), parents

def generate_uit_response(query, retrieved_docs):
    if not retrieved_docs:
        return "Không tìm thấy nội dung quy định phù hợp trong cơ sở dữ liệu hiện tại."

    context_text, _ = build_generation_context(retrieved_docs)
    stage_log(f"🧱 Context generation: {len(context_text):,} ký tự.")

    if not context_text.strip():
        return "Không tìm thấy nội dung quy định phù hợp trong cơ sở dữ liệu hiện tại."

    system_prompt = (
        "Bạn là trợ lý tra cứu quy định đào tạo của Trường Đại học Công nghệ Thông tin (UIT).\n\n"
        "NGUYÊN TẮC BẮT BUỘC:\n"
        "- Chỉ trả lời dựa trên các nguồn được cung cấp trong Context.\n"
        "- Không tự suy diễn, không bổ sung quy định hoặc số liệu không có trong Context.\n"
        "- Nếu Context chưa đủ để kết luận, hãy nói rõ rằng chưa đủ thông tin.\n"
        "- Ưu tiên trả lời trực tiếp, ngắn gọn và đúng thuật ngữ của văn bản.\n"
        "- Khi nêu một quy định, hãy chỉ ra Điều hoặc nguồn tương ứng nếu Context cung cấp thông tin đó.\n"
        "- Nếu các nguồn có vẻ mâu thuẫn, không tự quyết định nguồn nào còn hiệu lực; hãy nêu rõ sự khác nhau.\n"
        "- Không nhắc lại toàn bộ Context."
    )

    user_message = (
        f"CONTEXT:\n{context_text}\n\n"
        f"CÂU HỎI:\n{query}\n\n"
        "Hãy trả lời câu hỏi dựa hoàn toàn trên Context trên."
    )

    try:
        stage_log(f"🤖 Gửi context sang Ollama model {OLLAMA_MODEL_NAME}...")
        started_at = time.perf_counter()

        response = OLLAMA_CLIENT.chat(
            model=OLLAMA_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            options={
                "temperature": OLLAMA_TEMPERATURE,
                "num_ctx": OLLAMA_NUM_CTX
            }
        )

        answer = clean_llm_text(response["message"]["content"])
        stage_log(f"✅ Ollama trả lời trong {time.perf_counter() - started_at:.2f}s.")
        return answer

    except Exception as e:
        return f"Lỗi kết nối Ollama: {str(e)}"


# ============================================================
# ONE-SHOT API
# ============================================================

def answer_uit_question(user_query, chat_history=None, return_debug=False):
    reranked_docs, rewritten_query = retrieve_for_chat(user_query, chat_history or [])
    answer = generate_uit_response(user_query, reranked_docs)

    if not return_debug:
        return answer

    context_text, parent_candidates = build_generation_context(reranked_docs)

    retrieval_debug = []

    for rank, (doc, rerank_score) in enumerate(reranked_docs, start=1):
        metadata = doc.metadata or {}

        retrieval_debug.append(
            {
                "rank": rank,
                "chunk_id": metadata.get("chunk_id"),
                "parent_id": metadata.get("parent_id"),
                "chunk_type": metadata.get("chunk_type"),
                "document_title": metadata.get("document_title"),
                "doc_number": metadata.get("doc_number"),
                "chapter_number": metadata.get("chapter_number"),
                "article_number": metadata.get("article_number"),
                "clause_number": metadata.get("clause_number"),
                "point_label": metadata.get("point_label"),
                "dense_rank": metadata.get("_dense_rank"),
                "bm25_rank": metadata.get("_bm25_rank"),
                "rrf_score": metadata.get("_rrf_score"),
                "legal_boost": metadata.get("_legal_boost"),
                "retrieval_score": metadata.get("_retrieval_score"),
                "rerank_score": float(rerank_score),
                "content": metadata.get("content", ""),
                "retrieval_text": doc.page_content
            }
        )

    parent_debug = []

    for rank, item in enumerate(parent_candidates, start=1):
        parent = item["parent"]
        doc_meta = item["document_metadata"]

        parent_debug.append(
            {
                "rank": rank,
                "parent_id": item["parent_id"],
                "document_title": doc_meta.get("document_title"),
                "doc_number": doc_meta.get("doc_number"),
                "chapter_number": parent.get("chapter_number"),
                "article_number": parent.get("article_number"),
                "best_rerank_score": item["best_rerank_score"],
                "child_hit_count": item["hit_count"],
                "focused_content": item["focused_content"]
            }
        )

    return {
        "answer": answer,
        "original_query": user_query,
        "rewritten_query": rewritten_query,
        "retrieved_chunks": retrieval_debug,
        "expanded_parents": parent_debug,
        "context": context_text
    }

def diagnose_gold_rank(query, gold_phrase):
    query = normalize_query_text(query)
    gold_phrase = gold_phrase.lower()

    gold_ids = {
        get_chunk_id(doc)
        for doc in ALL_DOCS
        if gold_phrase in doc.metadata.get("content", "").lower()
        or gold_phrase in doc.page_content.lower()
    }

    if not gold_ids:
        print("❌ Gold chunk không tồn tại trong ALL_DOCS")
        return

    print("\n===== GOLD CHUNKS =====")
    for doc in ALL_DOCS:
        if get_chunk_id(doc) in gold_ids:
            print("chunk_id:", get_chunk_id(doc))
            print("content:", doc.metadata.get("content", ""))

    print("\n===== DENSE =====")
    dense_results = dense_search(query, top_k=len(ALL_DOCS))

    for rank, (doc, score) in enumerate(dense_results, 1):
        if get_chunk_id(doc) in gold_ids:
            print("Dense rank:", rank)
            print("Dense score:", score)
            break

    print("\n===== BM25 =====")
    bm25_results = bm25_search(query, top_k=len(ALL_DOCS))

    for rank, (doc, score) in enumerate(bm25_results, 1):
        if get_chunk_id(doc) in gold_ids:
            print("BM25 rank:", rank)
            print("BM25 score:", score)
            break

    print("\n===== RRF =====")
    rrf_results = query_uit_regulations(
        query,
        k=len(ALL_DOCS)
    )

    for rank, (doc, score) in enumerate(rrf_results, 1):
        if get_chunk_id(doc) in gold_ids:
            print("RRF rank:", rank)
            print("RRF score:", score)
            break

    print("\n===== PHORANKER =====")
    top_for_rerank = rrf_results[:100]

    reranked = rerank_documents(
        query,
        top_for_rerank,
        top_k=len(top_for_rerank)
    )

    for rank, (doc, score) in enumerate(reranked, 1):
        if get_chunk_id(doc) in gold_ids:
            print("PhoRanker rank:", rank)
            print("PhoRanker score:", score)
            break
# ============================================================
# TEST NHANH KHI CHẠY TRỰC TIẾP
# ============================================================

if __name__ == "__main__":
    print("\n✅ AI Core đã sẵn sàng.")
    # DEBUG
    # diagnose_gold_rank(
    #     "Quy định nào liên quan đến việc chọn lựa cán bộ phản biện?",
    #     "không được là người có quan hệ ruột thịt"
    # )
    # DEBUG
    print("Nhập 'exit' để thoát.\n")

    while True:
        user_query = input("Bạn: ").strip()

        if user_query.lower() in {"exit", "quit", "q"}:
            break

        if not user_query:
            continue

        result = answer_uit_question(user_query, chat_history=[], return_debug=True)
        # print("\n===== TOP RETRIEVED CHUNKS =====")
        # for item in result["retrieved_chunks"]:
        #     print(f"\nRank: {item['rank']}")
        #     print(f"Dense: {item['dense_rank']}")
        #     print(f"BM25: {item['bm25_rank']}")
        #     print(f"RRF: {item['rrf_score']}")
        #     print(f"PhoRanker: {item['rerank_score']}")
        #     print(f"Điều: {item['article_number']}")
        #     print(f"Khoản: {item['clause_number']}")
        #     print("CONTENT:")
        #     print(item["content"])

        #     if DEBUG_SHOW_RETRIEVAL_TEXT:
        #         print("RETRIEVAL TEXT:")
        #         print(item["retrieval_text"])

        # print("\n===== PARENT EXPANSION =====")
        # for item in result["expanded_parents"]:
        #     print(f"\nParent: {item['parent_id']}")
        #     print(f"Điều: {item['article_number']}")
        #     print(item["focused_content"])

        # if DEBUG_SHOW_FINAL_CONTEXT:
        #     print("\n===== FINAL CONTEXT GỬI QWEN =====")
        #     print(result["context"])

        print("\n===== ANSWER =====")
        print(result["answer"])
        # print(f"\nUIT Assistant: {result}\n")