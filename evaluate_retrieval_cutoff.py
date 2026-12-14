import argparse
import importlib
import json
import os
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

DEFAULT_CSV = r"data_csv\test_100_v2.csv"
DEFAULT_CORE_MODULE = "ai_core"

QUESTION_COLUMN = "question"
GOLD_CONTEXT_COLUMN = "context"
GOLD_ARTICLE_COLUMN = "article"
GOLD_DOCUMENT_COLUMN = "document"
EXTRACTIVE_ANSWER_COLUMN = "extractive answer"
ABSTRACTIVE_ANSWER_COLUMN = "abstractive answer"

ANSWER_COVERAGE_THRESHOLD = 0.85
CONTEXT_CHILD_COVERAGE_THRESHOLD = 0.72


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    text = re.sub(r"[^\wÀ-ỹĐđ]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokens(text):
    return normalize_text(text).split()


def token_recall(needle, haystack):
    needle_tokens = tokens(needle)
    haystack_tokens = tokens(haystack)
    if not needle_tokens:
        return 0.0
    needle_counter = Counter(needle_tokens)
    haystack_counter = Counter(haystack_tokens)
    matched = sum(min(count, haystack_counter[token]) for token, count in needle_counter.items())
    return matched / sum(needle_counter.values())

def split_evidence_windows(text, max_chars=600):
    paragraphs = [
        p.strip()
        for p in re.split(r"\n+", str(text or ""))
        if p.strip()
    ]

    windows = []

    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            windows.append(paragraph)
        else:
            for i in range(0, len(paragraph), max_chars):
                windows.append(
                    paragraph[i:i + max_chars]
                )

    return windows


def local_evidence_match(answer, context, threshold=0.85, window_size=3):
    paragraphs = [
        p.strip()
        for p in re.split(r"\n+", str(context or ""))
        if p.strip()
    ]

    best_coverage = 0.0

    for i in range(len(paragraphs)):
        window = "\n".join(
            paragraphs[i:i + window_size]
        )

        hit, coverage = text_contains_robust(
            answer,
            window,
            threshold
        )

        best_coverage = max(
            best_coverage,
            coverage
        )

        if hit:
            return True, coverage

    return False, best_coverage

def text_contains_robust(needle, haystack, threshold=0.85):
    needle_n = normalize_text(needle)
    haystack_n = normalize_text(haystack)
    if not needle_n or not haystack_n:
        return False, 0.0
    if needle_n in haystack_n:
        return True, 1.0
    coverage = token_recall(needle_n, haystack_n)
    return coverage >= threshold, coverage


def parse_article_number(article_text):
    match = re.search(r"\bđiều\s+(\d+[a-zA-Z]?)\b", str(article_text or ""), re.I)
    return match.group(1).lower() if match else None

def normalize_document_value(value):
    text = normalize_text(value)
    text = re.sub(r"\.(docx|doc|pdf)$", "", text)
    return text

def normalize_article_value(value):
    if value is None:
        return None
    return str(value).strip().lower()

from difflib import SequenceMatcher


def normalize_document_value(value):
    text = normalize_text(value)

    text = re.sub(r"\.(docx|doc|pdf)$", "", text)
    text = re.sub(r"\(\s*ban hành theo.*$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def document_similarity(a, b):
    a = normalize_document_value(a)
    b = normalize_document_value(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio()

def get_doc_text(doc):
    metadata = doc.metadata or {}
    content = str(metadata.get("content", "") or "")
    retrieval_text = str(doc.page_content or "")
    return content, retrieval_text


def get_doc_id(core, doc):
    return core.get_chunk_id(doc)


def get_doc_parent_id(doc):
    return str((doc.metadata or {}).get("parent_id") or "")

def map_gold_chunks(core, gold_context, gold_article, gold_document, extractive_answer):
    article_number = parse_article_number(gold_article)
    gold_document_n = normalize_document_value(gold_document)

    gold_docs = []
    candidates_debug = []

    for doc in core.ALL_DOCS:
        metadata = doc.metadata or {}

        doc_article = normalize_article_value(metadata.get("article_number"))

        # Metadata hiện tại của index có document_title
        doc_document = (
            metadata.get("document_title")
            or metadata.get("source_file")
            or metadata.get("title")
            or ""
        )
        doc_document_n = normalize_document_value(doc_document)

        content, retrieval_text = get_doc_text(doc)

        article_match = (
            article_number is not None
            and doc_article == article_number
        )

        # Cho phép match hai chiều vì tên document trong CSV
        # có thể ngắn hơn title đầy đủ trong metadata
        document_match = (
            bool(gold_document_n)
            and (
                gold_document_n == doc_document_n
                or gold_document_n in doc_document_n
                or doc_document_n in gold_document_n
            )
        )

        answer_hit_content, answer_cov_content = text_contains_robust(
            extractive_answer,
            content,
            ANSWER_COVERAGE_THRESHOLD
        )

        answer_hit_retrieval, answer_cov_retrieval = text_contains_robust(
            extractive_answer,
            retrieval_text,
            ANSWER_COVERAGE_THRESHOLD
        )

        answer_hit = answer_hit_content or answer_hit_retrieval
        answer_coverage = max(
            answer_cov_content,
            answer_cov_retrieval
        )

        context_child_coverage = (
            token_recall(content, gold_context)
            if content.strip()
            else 0.0
        )

        context_match = (
            context_child_coverage
            >= CONTEXT_CHILD_COVERAGE_THRESHOLD
        )

        candidates_debug.append({
            "doc": doc,
            "article_match": article_match,
            "document_match": document_match,
            "answer_hit": answer_hit,
            "answer_coverage": answer_coverage,
            "context_child_coverage": context_child_coverage,
            "context_match": context_match
        })

    # 1. answer + article + document
    mapping_method = "answer_article_document"

    for item in candidates_debug:
        if (
            item["answer_hit"]
            and item["article_match"]
            and item["document_match"]
        ):
            gold_docs.append(item["doc"])


    # 2. context + article + document
    if not gold_docs:
        mapping_method = "context_article_document"

        for item in candidates_debug:
            if (
                item["context_match"]
                and item["article_match"]
                and item["document_match"]
            ):
                gold_docs.append(item["doc"])


    # 3. answer + article
    if not gold_docs:
        mapping_method = "answer_article"

        for item in candidates_debug:
            if (
                item["answer_hit"]
                and item["article_match"]
            ):
                gold_docs.append(item["doc"])


    # 4. context + article
    if not gold_docs:
        mapping_method = "context_article"

        for item in candidates_debug:
            if (
                item["context_match"]
                and item["article_match"]
            ):
                gold_docs.append(item["doc"])


    # 5. answer + document
    if not gold_docs:
        mapping_method = "answer_document"

        for item in candidates_debug:
            if (
                item["answer_hit"]
                and item["document_match"]
            ):
                gold_docs.append(item["doc"])


    # 6. Không dùng answer-only
    # if not gold_docs:
    #     mapping_method = "failed"
    if not gold_docs:
        print("\n========== GOLD MAPPING FAILED ==========")
        print("Gold document :", gold_document)
        print("Gold article  :", gold_article)
        print("Parsed article:", article_number)
        print("Gold answer   :", extractive_answer)

        same_article = [
            item for item in candidates_debug
            if item["article_match"]
        ]

        same_document = [
            item for item in candidates_debug
            if item["document_match"]
        ]

        print("Same article candidates :", len(same_article))
        print("Same document candidates:", len(same_document))

        same_article_document = [
            item for item in candidates_debug
            if item["article_match"] and item["document_match"]
        ]

        print(
            "Same article + document :",
            len(same_article_document)
        )

        best_joint = sorted(
            same_article_document,
            key=lambda x: (
                x["answer_coverage"],
                x["context_child_coverage"],
            ),
            reverse=True
        )[:5]

        print("\nTop joint candidates:")

        for item in best_joint:
            md = item["doc"].metadata or {}

            print({
                "file": md.get("source_file"),
                "article": md.get("article_number"),
                "answer_hit": item["answer_hit"],
                "answer_cov": round(item["answer_coverage"], 3),
                "context_cov": round(
                    item["context_child_coverage"], 3
                ),
                "content": str(
                    md.get("content", "")
                )[:300],
            })

        best = sorted(
            candidates_debug,
            key=lambda x: (
                x["article_match"],
                x["document_match"],
                x["answer_coverage"],
                x["context_child_coverage"],
            ),
            reverse=True
        )[:5]

        for item in best:
            md = item["doc"].metadata or {}

            print({
                "file": md.get("source_file"),
                "article": md.get("article_number"),
                "article_match": item["article_match"],
                "document_match": item["document_match"],
                "answer_hit": item["answer_hit"],
                "answer_cov": round(item["answer_coverage"], 3),
                "context_cov": round(item["context_child_coverage"], 3),
                "content": str(md.get("content", ""))[:250],
            })

        mapping_method = "failed"


    return gold_docs, mapping_method, article_number

def best_rank(results, gold_ids, core):
    for rank, item in enumerate(results, start=1):
        doc = item[0] if isinstance(item, (tuple, list)) else item
        if get_doc_id(core, doc) in gold_ids:
            score = None
            if isinstance(item, (tuple, list)) and len(item) > 1:
                try:
                    score = float(item[1])
                except Exception:
                    score = None
            return rank, score
    return None, None



def get_augmented_source_hits(rrf_results, gold_ids, core):
    exact_acronym_hit = 0
    acronym_expansion_hit = 0
    alias_expansion_hit = 0
    exact_metadata_hit = 0
    matched_sources = set()

    for item in rrf_results:
        doc = item[0] if isinstance(item, (tuple, list)) else item
        if get_doc_id(core, doc) not in gold_ids:
            continue

        for source_info in (doc.metadata or {}).get("_retrieval_sources", []) or []:
            source = str(source_info.get("source", "") if isinstance(source_info, dict) else source_info)
            if not source:
                continue

            matched_sources.add(source)

            if source.startswith("exact_acronym:"):
                exact_acronym_hit = 1
            elif source.startswith("dense:acronym:") or source.startswith("bm25:acronym:"):
                acronym_expansion_hit = 1
            elif source.startswith("dense:alias:") or source.startswith("bm25:alias:"):
                alias_expansion_hit = 1
            elif source == "exact_metadata":
                exact_metadata_hit = 1

    return {
        "exact_acronym_hit": exact_acronym_hit,
        "acronym_expansion_hit": acronym_expansion_hit,
        "alias_expansion_hit": alias_expansion_hit,
        "exact_metadata_hit": exact_metadata_hit,
        "matched_augmented_sources": json.dumps(sorted(matched_sources), ensure_ascii=False)
    }


def normalize_query_with_core(core, query):
    if hasattr(core, "normalize_query_text"):
        return core.normalize_query_text(query)
    return str(query or "").strip()


def diagnose_one(core, question, gold_context, gold_article, gold_document, extractive_answer):
    query = normalize_query_with_core(core, question)

    gold_docs, mapping_method, article_number = map_gold_chunks(core, gold_context, gold_article, gold_document, extractive_answer)
    gold_ids = {get_doc_id(core, doc) for doc in gold_docs}
    gold_parent_ids = {get_doc_parent_id(doc) for doc in gold_docs if get_doc_parent_id(doc)}

    result = {
        "normalized_query": query,
        "gold_article_number": article_number,
        "gold_mapping_method": mapping_method,
        "gold_chunk_count": len(gold_ids),
        "gold_chunk_ids": json.dumps(sorted(gold_ids), ensure_ascii=False),
        "gold_parent_ids": json.dumps(sorted(gold_parent_ids), ensure_ascii=False)
    }

    if not gold_ids:
        result.update({
            "dense_best_rank": np.nan,
            "bm25_best_rank": np.nan,
            "dense_hit_topk": 0,
            "bm25_hit_topk": 0,
            "first_stage_union_hit": 0,
            "exact_acronym_hit": 0,
            "acronym_expansion_hit": 0,
            "alias_expansion_hit": 0,
            "exact_metadata_hit": 0,
            "augmented_first_stage_hit": 0,
            "matched_augmented_sources": "[]",
            "rrf_best_rank": np.nan,
            "rrf_hit_runtime_topk": 0,
            "rerank_candidate_hit": 0,
            "phoranker_best_rank": np.nan,
            "phoranker_hit_topk": 0,
            "parent_hit": 0,
            "final_context_evidence_hit": 0,
            "final_context_evidence_coverage": 0.0,
            "cutoff_stage": "gold_mapping_failed"
        })
        return result

    dense_results = core.dense_search(query, top_k=core.DENSE_TOP_K)
    dense_rank, dense_score = best_rank(dense_results, gold_ids, core)

    bm25_results = core.bm25_search(query, top_k=core.BM25_TOP_K)
    bm25_rank, bm25_score = best_rank(bm25_results, gold_ids, core)

    dense_hit = int(dense_rank is not None)
    bm25_hit = int(bm25_rank is not None)
    union_hit = int(dense_hit or bm25_hit)

    rrf_request_k = max(300, core.RRF_TOP_K, core.RERANK_CANDIDATE_TOP_K)
    rrf_all = core.query_uit_regulations(query, k=rrf_request_k)
    rrf_rank, rrf_score = best_rank(rrf_all, gold_ids, core)
    rrf_runtime_hit = int(rrf_rank is not None and rrf_rank <= core.RRF_TOP_K)

    augmented_hits = get_augmented_source_hits(rrf_all, gold_ids, core)
    exact_acronym_hit = augmented_hits["exact_acronym_hit"]
    acronym_expansion_hit = augmented_hits["acronym_expansion_hit"]
    alias_expansion_hit = augmented_hits["alias_expansion_hit"]
    exact_metadata_hit = augmented_hits["exact_metadata_hit"]

    augmented_first_stage_hit = int(
        union_hit
        or exact_acronym_hit
        or acronym_expansion_hit
        or alias_expansion_hit
        or exact_metadata_hit
    )

    rerank_candidate_k = core.RERANK_CANDIDATE_TOP_K
    rerank_candidates = rrf_all[:rerank_candidate_k]
    rerank_candidate_rank, _ = best_rank(rerank_candidates, gold_ids, core)
    rerank_candidate_hit = int(rerank_candidate_rank is not None)

    reranked_all = core.rerank_documents(query, rerank_candidates, top_k=rerank_candidate_k)
    phoranker_rank, phoranker_score = best_rank(reranked_all, gold_ids, core)
    phoranker_hit = int(phoranker_rank is not None and phoranker_rank <= core.RERANK_TOP_K)

    reranked_runtime = reranked_all[:core.RERANK_TOP_K]
    final_context_text, parent_candidates = core.build_generation_context(
        reranked_runtime,
        max_parents=core.MAX_PARENTS,
        max_context_chars=core.MAX_CONTEXT_CHARS
    )

    returned_parent_ids = {
        str(item.get("parent_id") or "")
        for item in parent_candidates
        if item.get("parent_id")
    }
    parent_hit = int(bool(gold_parent_ids & returned_parent_ids))

    evidence_hit, evidence_coverage = local_evidence_match(
        extractive_answer,
        final_context_text,
        ANSWER_COVERAGE_THRESHOLD
    )

    if not augmented_first_stage_hit:
        cutoff_stage = "first_stage_all_branches"
    elif rrf_rank is None:
        cutoff_stage = "rrf_missing"
    elif rrf_rank > core.RRF_TOP_K:
        cutoff_stage = "rrf_topk_cutoff"
    elif rrf_rank > core.RERANK_CANDIDATE_TOP_K:
        cutoff_stage = "rerank_candidate_cutoff"
    elif phoranker_rank is None:
        cutoff_stage = "phoranker_missing"
    elif phoranker_rank > core.RERANK_TOP_K:
        cutoff_stage = "phoranker_topk_cutoff"
    elif not parent_hit:
        cutoff_stage = "parent_expansion_cutoff"
    elif not evidence_hit:
        cutoff_stage = "final_context_truncation"
    else:
        cutoff_stage = "retrieval_success"

    result.update({
        "dense_best_rank": dense_rank if dense_rank is not None else np.nan,
        "dense_best_score": dense_score if dense_score is not None else np.nan,
        "bm25_best_rank": bm25_rank if bm25_rank is not None else np.nan,
        "bm25_best_score": bm25_score if bm25_score is not None else np.nan,
        "dense_hit_topk": dense_hit,
        "bm25_hit_topk": bm25_hit,
        "first_stage_union_hit": union_hit,
        "exact_acronym_hit": exact_acronym_hit,
        "acronym_expansion_hit": acronym_expansion_hit,
        "alias_expansion_hit": alias_expansion_hit,
        "exact_metadata_hit": exact_metadata_hit,
        "augmented_first_stage_hit": augmented_first_stage_hit,
        "matched_augmented_sources": augmented_hits["matched_augmented_sources"],
        "rrf_best_rank": rrf_rank if rrf_rank is not None else np.nan,
        "rrf_best_score": rrf_score if rrf_score is not None else np.nan,
        "rrf_hit_runtime_topk": rrf_runtime_hit,
        "rerank_candidate_rank": rerank_candidate_rank if rerank_candidate_rank is not None else np.nan,
        "rerank_candidate_hit": rerank_candidate_hit,
        "phoranker_best_rank": phoranker_rank if phoranker_rank is not None else np.nan,
        "phoranker_best_score": phoranker_score if phoranker_score is not None else np.nan,
        "phoranker_hit_topk": phoranker_hit,
        "parent_hit": parent_hit,
        "final_context_evidence_hit": int(evidence_hit),
        "final_context_evidence_coverage": float(evidence_coverage),
        "cutoff_stage": cutoff_stage,
        "final_context": final_context_text
    })

    return result


def build_summary(detail_df, core):
    valid = detail_df[detail_df["gold_mapping_method"] != "failed"].copy()

    rows = [
        {"metric": "gold_mapping_rate", "value": float((detail_df["gold_mapping_method"] != "failed").mean()), "n": len(detail_df)},
        {"metric": f"dense_recall_at_{core.DENSE_TOP_K}", "value": float(valid["dense_hit_topk"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": f"bm25_recall_at_{core.BM25_TOP_K}", "value": float(valid["bm25_hit_topk"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "original_hybrid_union_recall", "value": float(valid["first_stage_union_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "exact_acronym_recall", "value": float(valid["exact_acronym_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "acronym_expansion_recall", "value": float(valid["acronym_expansion_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "alias_expansion_recall", "value": float(valid["alias_expansion_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "augmented_first_stage_recall", "value": float(valid["augmented_first_stage_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": f"rrf_recall_at_{core.RRF_TOP_K}", "value": float(valid["rrf_hit_runtime_topk"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": f"rerank_candidate_recall_at_{core.RERANK_CANDIDATE_TOP_K}", "value": float(valid["rerank_candidate_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": f"phoranker_recall_at_{core.RERANK_TOP_K}", "value": float(valid["phoranker_hit_topk"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": f"parent_recall_at_{core.MAX_PARENTS}", "value": float(valid["parent_hit"].mean()) if len(valid) else np.nan, "n": len(valid)},
        {"metric": "final_context_evidence_recall", "value": float(valid["final_context_evidence_hit"].mean()) if len(valid) else np.nan, "n": len(valid)}
    ]

    for stage, count in detail_df["cutoff_stage"].value_counts(dropna=False).items():
        rows.append({
            "metric": f"cutoff::{stage}",
            "value": float(count / len(detail_df)) if len(detail_df) else np.nan,
            "n": int(count)
        })

    return pd.DataFrame(rows)


def run(args):
    df = pd.read_csv(args.csv)
    # print("\n===== TEST DOCUMENT VALUES =====")
    # if args.document_column in df.columns:
    #     print(df[args.document_column].dropna().unique()[:20])
    # else:
    #     print("Không tìm thấy cột document")

    required = [
        args.question_column,
        args.context_column,
        args.article_column,
        args.document_column,
        args.extractive_column
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"CSV thiếu cột bắt buộc: {missing}")

    df = df.dropna(subset=[args.question_column, args.context_column, args.extractive_column]).copy()

    if args.limit > 0:
        df = df.head(args.limit)

    print(f"⚙️ Import core: {args.core_module}")
    core = importlib.import_module(args.core_module)

    from difflib import SequenceMatcher
    
    print("\n===== DOCUMENT MATCH DEBUG =====")

    faiss_titles = sorted({
        str((doc.metadata or {}).get("document_title", "")).strip()
        for doc in core.ALL_DOCS
        if (doc.metadata or {}).get("document_title")
    })

    for gold_doc in df[args.document_column].dropna().unique():
        gold_n = normalize_document_value(gold_doc)

        scored = []

        for title in faiss_titles:
            title_n = normalize_document_value(title)

            score = SequenceMatcher(
                None,
                gold_n,
                title_n
            ).ratio()

            substring_match = (
                gold_n in title_n
                or title_n in gold_n
            )

            scored.append(
                (score, substring_match, title)
            )

        scored.sort(
            key=lambda x: (x[1], x[0]),
            reverse=True
        )

        best_score, substring_match, best_title = scored[0]

        print("\nCSV :", gold_doc)
        print("BEST:", best_title)
        print(
            "substring =",
            substring_match,
            "| similarity =",
            round(best_score, 3)
        )

    DEBUG_KEYWORDS = [
        "liên thông",
        "giáo trình",
        "ngoài giờ",
        "trực tuyến",
        "cập nhật chương trình",
    ]

    print("\n===== SEARCH PROBLEM DOCUMENTS =====")

    seen = set()

    for doc in core.ALL_DOCS:
        md = doc.metadata or {}

        source_file = str(md.get("source_file", ""))
        title = str(md.get("document_title", ""))

        key = (source_file, title)

        if key in seen:
            continue

        seen.add(key)

        search_text = normalize_text(
            source_file + " " + title
        )

        for keyword in DEBUG_KEYWORDS:
            if normalize_text(keyword) in search_text:
                print("\nKEYWORD :", keyword)
                print("FILE    :", source_file)
                print("TITLE   :", title)
                print("DOC_ID  :", md.get("doc_id"))
                break
    print("\n===== SAMPLE FAISS METADATA =====")
    for i, doc in enumerate(core.ALL_DOCS[:5]):
        print(f"[{i}] {doc.metadata}")

    if hasattr(core, "DEBUG_STAGE_LOG"):
        core.DEBUG_STAGE_LOG = False

    required_core = [
        "ALL_DOCS",
        "dense_search",
        "bm25_search",
        "query_uit_regulations",
        "rerank_documents",
        "build_generation_context",
        "get_chunk_id"
    ]
    missing_core = [name for name in required_core if not hasattr(core, name)]
    if missing_core:
        raise AttributeError(f"AI core thiếu thành phần diagnostic: {missing_core}")

    print("=" * 78)
    print("RETRIEVAL CUTOFF DIAGNOSTIC")
    print("=" * 78)
    print(f"Samples         : {len(df)}")
    print(f"Dense top-K     : {core.DENSE_TOP_K}")
    print(f"BM25 top-K      : {core.BM25_TOP_K}")
    print(f"RRF top-K       : {core.RRF_TOP_K}")
    print(f"Rerank candidate: {core.RERANK_CANDIDATE_TOP_K}")
    print(f"PhoRanker top-K : {core.RERANK_TOP_K}")
    print(f"Parent top-K    : {core.MAX_PARENTS}")
    print(f"Exact acronym   : {getattr(core, 'ENABLE_EXACT_ACRONYM', False)}")
    print(f"Acronym expand  : {getattr(core, 'ENABLE_ACRONYM_EXPANSION', False)}")
    print(f"Alias expand    : {getattr(core, 'ENABLE_ALIAS_EXPANSION', False)}")

    results = []

    for ordinal, (source_index, row) in enumerate(df.iterrows(), start=1):
        question = str(row[args.question_column])
        gold_context = str(row[args.context_column])
        gold_article = str(row[args.article_column]) if pd.notna(row[args.article_column]) else ""
        extractive_answer = str(row[args.extractive_column])
        gold_document = (
            str(row[args.document_column])
            if pd.notna(row[args.document_column])
            else ""
        )

        diagnostic = diagnose_one(core, question, gold_context, gold_article, gold_document, extractive_answer)

        entry = {
            "source_index": source_index,
            "question": question,
            "gold_article": gold_article,
            "extractive_answer": extractive_answer,
            "gold_context": gold_context,
            "gold_document": gold_document,
            **diagnostic
        }

        if args.abstractive_column in df.columns:
            entry["abstractive_answer"] = row.get(args.abstractive_column)

        results.append(entry)

        print(
            f"[{ordinal:03d}/{len(df):03d}] "
            f"{diagnostic['cutoff_stage']:<28} | "
            f"D={diagnostic.get('dense_best_rank')} "
            f"B={diagnostic.get('bm25_best_rank')} "
            f"RRF={diagnostic.get('rrf_best_rank')} "
            f"PR={diagnostic.get('phoranker_best_rank')} "
            f"| EX={diagnostic.get('exact_acronym_hit', 0)} "
            f"ACR={diagnostic.get('acronym_expansion_hit', 0)} "
            f"AL={diagnostic.get('alias_expansion_hit', 0)}"
        )

    detail_df = pd.DataFrame(results)
    summary_df = build_summary(detail_df, core)
    print("\n===== GOLD MAPPING METHODS =====")
    print(
        detail_df["gold_mapping_method"]
        .value_counts(dropna=False)
    )

    os.makedirs(args.output_dir, exist_ok=True)

    detail_path = os.path.join(args.output_dir, "retrieval_cutoff_detail.csv")
    summary_path = os.path.join(args.output_dir, "retrieval_cutoff_summary.csv")
    failures_path = os.path.join(args.output_dir, "retrieval_cutoff_failures.csv")

    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    detail_df[detail_df["cutoff_stage"] != "retrieval_success"].to_csv(failures_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(summary_df.to_string(index=False))

    print("\nCutoff distribution:")
    print(detail_df["cutoff_stage"].value_counts().to_string())

    print(f"\nDetail  : {detail_path}")
    print(f"Summary : {summary_path}")
    print(f"Failures: {failures_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Xác định tầng retrieval nào làm mất gold evidence.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--core-module", default=DEFAULT_CORE_MODULE)
    parser.add_argument("--question-column", default=QUESTION_COLUMN)
    parser.add_argument("--context-column", default=GOLD_CONTEXT_COLUMN)
    parser.add_argument("--article-column", default=GOLD_ARTICLE_COLUMN)
    parser.add_argument("--document-column",default=GOLD_DOCUMENT_COLUMN)
    parser.add_argument("--extractive-column", default=EXTRACTIVE_ANSWER_COLUMN)
    parser.add_argument("--abstractive-column", default=ABSTRACTIVE_ANSWER_COLUMN)
    parser.add_argument("--output-dir", default="retrieval_diagnostic_ablation")
    parser.add_argument("--limit", type=int, default=0, help="0 = toàn bộ test set")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())