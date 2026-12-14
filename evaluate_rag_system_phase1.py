"""
Đánh giá end-to-end cho UIT Regulation RAG.

Gold/reference policy (theo yêu cầu):
- KHÔNG dùng cột `document` để chấm đúng/sai.
- KHÔNG dùng cột `article` để chấm đúng/sai.
- `extractive answer` = gold evidence cho retrieval/context.
- `abstractive answer` = gold/reference answer cho generation.
- `context` chỉ được lưu lại để debug/tham khảo, không dùng làm gold.

Input CSV mặc định cần các cột:
    context, article, document, question, extractive answer, abstractive answer

Các nhóm metric:
1) Retrieval deterministic (dựa trực tiếp trên extractive answer):
   - Precision@K, Recall@K, Hit@K, MRR, nDCG@K
   - Dense / BM25 / RRF / PhoRanker
   - Final-context evidence recall/coverage
2) Generation deterministic (dựa trên abstractive answer):
   - Token Precision/Recall/F1
   - ROUGE-L F1
   - Semantic cosine (dùng embedding model sẵn trong ai_core)
   - Exact numeric-fact Precision/Recall/F1
3) RAGAS (optional, LLM-as-a-judge):
   - ContextPrecision: reference = extractive answer
   - ContextRecall: reference = extractive answer
   - Faithfulness: response vs final retrieved context
   - FactualCorrectness(F1): response vs abstractive answer
   - --ragas-extended thêm FactualCorrectness precision/recall
4) Performance:
   - retrieval+rerank, context build, generation, end-to-end
   - mean/p50/p90/p95/p99

RAGAS hiện dùng Collections API. Có thể dùng Ollama qua OpenAI-compatible endpoint.
Ví dụ:
    pip install -U pandas numpy ragas openai
    python evaluate_rag_system.py --csv data_csv/test_100_v2.csv --core-module ai_core

Nếu dùng RAGAS + Ollama local:
    ollama serve
    python evaluate_rag_system.py \
        --csv data_csv/test_100_v2.csv \
        --judge-provider ollama \
        --judge-model qwen3:8b

Nếu chỉ chạy deterministic metrics, không gọi judge LLM:
    python evaluate_rag_system.py --no-ragas
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import statistics
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ============================================================
# DEFAULTS
# ============================================================
DEFAULT_CSV = r"data_csv\test_100_v2.csv"
DEFAULT_CORE_MODULE = "ai_core"
DEFAULT_OUTPUT_DIR = "rag_evaluation_results"

QUESTION_COLUMN = "question"
CONTEXT_COLUMN = "context"
ARTICLE_COLUMN = "article"
DOCUMENT_COLUMN = "document"
EXTRACTIVE_COLUMN = "extractive answer"
ABSTRACTIVE_COLUMN = "abstractive answer"

DEFAULT_EVIDENCE_THRESHOLD = 0.72
DEFAULT_RELEVANT_CHUNK_THRESHOLD = 0.55
DEFAULT_KS = (1, 3, 5, 8)


# ============================================================
# TEXT NORMALIZATION
# ============================================================
def safe_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def normalize_text(text: Any) -> str:
    text = unicodedata.normalize("NFC", safe_text(text)).lower()
    text = text.replace("≤", " <= ").replace("≥", " >= ")
    text = re.sub(r"[^\wÀ-ỹĐđ%+\-<>=/.,]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_tokens(text: Any) -> List[str]:
    return normalize_text(text).split()


def counter_overlap(a: Sequence[str], b: Sequence[str]) -> int:
    ca, cb = Counter(a), Counter(b)
    return sum(min(n, cb[t]) for t, n in ca.items())


def token_prf(reference: str, candidate: str) -> Tuple[float, float, float]:
    ref = word_tokens(reference)
    cand = word_tokens(candidate)
    if not ref and not cand:
        return 1.0, 1.0, 1.0
    if not ref or not cand:
        return 0.0, 0.0, 0.0
    overlap = counter_overlap(ref, cand)
    precision = overlap / len(cand) if cand else 0.0
    recall = overlap / len(ref) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def token_recall(needle: str, haystack: str) -> float:
    n = word_tokens(needle)
    h = word_tokens(haystack)
    if not n:
        return 0.0
    return counter_overlap(n, h) / len(n)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    # O(min(n,m)) memory.
    if len(b) > len(a):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, start=1):
            if x == y:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_f1(reference: str, candidate: str) -> float:
    ref = word_tokens(reference)
    cand = word_tokens(candidate)
    if not ref and not cand:
        return 1.0
    if not ref or not cand:
        return 0.0
    lcs = lcs_length(ref, cand)
    p = lcs / len(cand)
    r = lcs / len(ref)
    return 2 * p * r / (p + r) if p + r else 0.0


def split_evidence_units(text: str) -> List[str]:
    """Tách extractive answer thành các đơn vị bằng chứng nhỏ để tính recall.

    Không phụ thuộc article/document metadata. Một câu hỏi multi-condition có thể có
    nhiều evidence unit; Recall@K sẽ phản ánh bao nhiêu unit được lấy về.
    """
    text = safe_text(text)
    if not text:
        return []

    # Ưu tiên ngắt dòng/list; sau đó ngắt câu.
    coarse = [p.strip(" -•\t") for p in re.split(r"\n+", text) if p.strip()]
    units: List[str] = []
    for part in coarse:
        pieces = re.split(r"(?<=[.!?;:])\s+(?=[A-ZÀ-ỸĐ0-9])", part)
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            # Không để unit quá lớn; tách theo ';' nếu cần.
            if len(piece) > 700:
                sub = [s.strip() for s in re.split(r";\s+", piece) if s.strip()]
                units.extend(sub or [piece])
            else:
                units.append(piece)

    # Nếu toàn bộ answer chỉ là một câu rất dài, chia theo mệnh đề có đánh số.
    if len(units) == 1 and len(units[0]) > 1000:
        split2 = [s.strip() for s in re.split(r"(?=\b\d+[.)]\s+)", units[0]) if s.strip()]
        if len(split2) > 1:
            units = split2

    # Bỏ fragment quá ngắn nếu có unit khác tốt hơn.
    meaningful = [u for u in units if len(word_tokens(u)) >= 4]
    return meaningful or units


# ============================================================
# DOCUMENT -> TEXT
# ============================================================
def get_doc_display_text(doc: Any) -> str:
    md = getattr(doc, "metadata", {}) or {}
    content = safe_text(md.get("content"))
    page_content = safe_text(getattr(doc, "page_content", ""))
    return content or page_content


def unwrap_doc(item: Any) -> Any:
    if isinstance(item, (tuple, list)) and item:
        return item[0]
    return item


def contexts_from_results(results: Sequence[Any]) -> List[str]:
    return [get_doc_display_text(unwrap_doc(x)) for x in results if get_doc_display_text(unwrap_doc(x))]


def split_final_context(context_text: str) -> List[str]:
    """Chia final context theo block [Nguồn n | ...]."""
    text = safe_text(context_text)
    if not text:
        return []
    parts = re.split(r"(?=\[Nguồn\s+\d+\s*\|)", text, flags=re.I)
    blocks = [p.strip() for p in parts if p.strip()]
    return blocks or [text]


# ============================================================
# RETRIEVAL METRICS BASED ONLY ON EXTRACTIVE ANSWER
# ============================================================
def evidence_coverage(evidence_units: Sequence[str], context: str, threshold: float) -> Tuple[float, float, List[float]]:
    """Return (binary-unit-recall, mean-soft-coverage, per-unit coverage)."""
    if not evidence_units:
        return 0.0, 0.0, []
    coverages = [token_recall(unit, context) for unit in evidence_units]
    binary_recall = sum(c >= threshold for c in coverages) / len(coverages)
    mean_cov = float(np.mean(coverages)) if coverages else 0.0
    return float(binary_recall), mean_cov, coverages


def chunk_relevance(chunk_text: str, evidence_units: Sequence[str], threshold: float) -> Tuple[int, float]:
    """A chunk is relevant if it substantially contains at least one gold evidence unit."""
    if not chunk_text or not evidence_units:
        return 0, 0.0
    best = max(token_recall(unit, chunk_text) for unit in evidence_units)
    return int(best >= threshold), float(best)


def dcg_binary(relevances: Sequence[int]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def retrieval_metrics(
    results: Sequence[Any],
    extractive_answer: str,
    ks: Sequence[int],
    evidence_threshold: float,
    relevant_chunk_threshold: float,
) -> Dict[str, float]:
    units = split_evidence_units(extractive_answer)
    texts = contexts_from_results(results)
    relevances = [chunk_relevance(t, units, relevant_chunk_threshold)[0] for t in texts]

    out: Dict[str, float] = {}
    first_rel = next((i + 1 for i, rel in enumerate(relevances) if rel), None)
    out["mrr"] = 1.0 / first_rel if first_rel else 0.0
    out["first_relevant_rank"] = float(first_rel) if first_rel else np.nan

    for k in ks:
        k_eff = min(k, len(texts))
        top_texts = texts[:k_eff]
        top_rels = relevances[:k_eff]

        out[f"hit_at_{k}"] = float(any(top_rels)) if top_rels else 0.0
        out[f"precision_at_{k}"] = (sum(top_rels) / k) if k > 0 else 0.0

        joined = "\n\n".join(top_texts)
        recall, soft_cov, _ = evidence_coverage(units, joined, evidence_threshold)
        out[f"evidence_recall_at_{k}"] = recall
        out[f"evidence_soft_coverage_at_{k}"] = soft_cov

        # Binary nDCG: ideal ranking has the same number of relevant chunks in top-k,
        # placed at the top. This measures ranking quality, not gold doc metadata.
        dcg = dcg_binary(top_rels)
        ideal = sorted(top_rels, reverse=True)
        idcg = dcg_binary(ideal)
        out[f"ndcg_at_{k}"] = dcg / idcg if idcg > 0 else 0.0

    return out


# ============================================================
# GENERATION DETERMINISTIC METRICS
# ============================================================
NUMERIC_PATTERN = re.compile(
    r"(?<!\w)(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d+(?:[.,]\d+)?\s*%|\d+(?:[.,]\d+)?)(?!\w)",
    re.UNICODE,
)


def normalize_number_token(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace(",", "."))


def extract_numeric_facts(text: str) -> List[str]:
    return [normalize_number_token(m.group(0)) for m in NUMERIC_PATTERN.finditer(safe_text(text))]


def multiset_prf(reference_items: Sequence[str], candidate_items: Sequence[str]) -> Tuple[float, float, float]:
    r = Counter(reference_items)
    c = Counter(candidate_items)
    overlap = sum(min(n, c[k]) for k, n in r.items())
    if not reference_items and not candidate_items:
        return 1.0, 1.0, 1.0
    p = overlap / len(candidate_items) if candidate_items else 0.0
    rec = overlap / len(reference_items) if reference_items else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return p, rec, f1


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def deterministic_generation_metrics(core: Any, generated: str, abstractive_answer: str, compute_semantic: bool) -> Dict[str, float]:
    p, r, f1 = token_prf(abstractive_answer, generated)
    num_p, num_r, num_f1 = multiset_prf(extract_numeric_facts(abstractive_answer), extract_numeric_facts(generated))

    out = {
        "answer_token_precision": p,
        "answer_token_recall": r,
        "answer_token_f1": f1,
        "answer_rouge_l_f1": rouge_l_f1(abstractive_answer, generated),
        "numeric_precision": num_p,
        "numeric_recall": num_r,
        "numeric_f1": num_f1,
    }

    if compute_semantic:
        try:
            embeddings = getattr(core, "EMBEDDINGS")
            vecs = embeddings.embed_documents([abstractive_answer, generated])
            out["answer_semantic_cosine"] = cosine_similarity(vecs[0], vecs[1])
        except Exception as exc:
            print(f"⚠️ Semantic similarity skipped: {exc}")
            out["answer_semantic_cosine"] = np.nan
    else:
        out["answer_semantic_cosine"] = np.nan

    return out


# ============================================================
# RAGAS COLLECTIONS API (OPTIONAL)
# ============================================================
@dataclass
class RagasBundle:
    scorers: Dict[str, Any]


def build_ragas_bundle(args: argparse.Namespace) -> Optional[RagasBundle]:
    if args.no_ragas:
        return None

    try:
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness, FactualCorrectness
    except Exception as exc:
        print(f"⚠️ Không import được RAGAS Collections API: {exc}")
        print("   Chạy tiếp deterministic metrics. Cài: pip install -U ragas openai")
        return None

    system_prompt = (
        "Bạn là giám khảo đánh giá chatbot tra cứu quy định UIT. "
        "Đánh giá chặt chẽ theo nội dung tiếng Việt được cung cấp; không tự bổ sung kiến thức ngoài dữ liệu. "
        "Các con số, điều kiện, phủ định, ngưỡng tối thiểu/tối đa và ngoại lệ phải được xem là chi tiết quan trọng."
    )

    try:
        if args.judge_provider == "ollama":
            from openai import AsyncOpenAI

            base_url = args.ollama_openai_base.rstrip("/")
            if not base_url.endswith("/v1"):
                base_url += "/v1"
            client = AsyncOpenAI(base_url=base_url, api_key="ollama")
            llm = llm_factory(args.judge_model, client=client, system_prompt=system_prompt)

        elif args.judge_provider == "openai":
            from openai import AsyncOpenAI

            api_key = args.openai_api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Thiếu OPENAI_API_KEY hoặc --openai-api-key")
            client = AsyncOpenAI(api_key=api_key)
            llm = llm_factory(args.judge_model, client=client, system_prompt=system_prompt)
        else:
            raise ValueError(f"judge_provider không hỗ trợ: {args.judge_provider}")

        scorers: Dict[str, Any] = {
            "ragas_context_precision": ContextPrecision(llm=llm),
            "ragas_context_recall": ContextRecall(llm=llm),
            "ragas_faithfulness": Faithfulness(llm=llm),
            "ragas_factual_correctness_f1": FactualCorrectness(
                llm=llm, mode="f1", atomicity="high", coverage="high"
            ),
        }

        if args.ragas_extended:
            scorers["ragas_factual_correctness_precision"] = FactualCorrectness(
                llm=llm, mode="precision", atomicity="high", coverage="high"
            )
            scorers["ragas_factual_correctness_recall"] = FactualCorrectness(
                llm=llm, mode="recall", atomicity="high", coverage="high"
            )

        return RagasBundle(scorers=scorers)

    except Exception as exc:
        print(f"⚠️ Không khởi tạo được RAGAS judge: {exc}")
        print("   Chạy tiếp deterministic metrics.")
        return None


def ragas_score_one(
    bundle: Optional[RagasBundle],
    question: str,
    extractive_answer: str,
    abstractive_answer: str,
    generated_answer: str,
    retrieved_contexts: Sequence[str],
    final_contexts: Sequence[str],
) -> Dict[str, float]:
    if bundle is None:
        return {}

    out: Dict[str, float] = {}

    for name, scorer in bundle.scorers.items():
        try:
            if name == "ragas_context_precision":
                result = scorer.score(
                    user_input=question,
                    reference=extractive_answer,
                    retrieved_contexts=list(retrieved_contexts),
                )
            elif name == "ragas_context_recall":
                result = scorer.score(
                    user_input=question,
                    reference=extractive_answer,
                    retrieved_contexts=list(retrieved_contexts),
                )
            elif name == "ragas_faithfulness":
                result = scorer.score(
                    user_input=question,
                    response=generated_answer,
                    retrieved_contexts=list(final_contexts) or list(retrieved_contexts),
                )
            elif name.startswith("ragas_factual_correctness"):
                result = scorer.score(
                    response=generated_answer,
                    reference=abstractive_answer,
                )
            else:
                continue

            value = getattr(result, "value", result)
            out[name] = float(value)
        except Exception as exc:
            print(f"   ⚠️ {name} lỗi: {type(exc).__name__}: {exc}")
            out[name] = np.nan

    return out


# ============================================================
# LATENCY SUMMARY
# ============================================================
def percentile(values: Sequence[float], q: float) -> float:
    vals = [float(v) for v in values if pd.notna(v)]
    return float(np.percentile(vals, q)) if vals else np.nan


def latency_summary(detail_df: pd.DataFrame, columns: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for col in columns:
        if col not in detail_df.columns:
            continue
        vals = pd.to_numeric(detail_df[col], errors="coerce").dropna().tolist()
        if not vals:
            continue
        rows.extend(
            [
                {"group": "latency", "metric": f"{col}_mean", "value": float(np.mean(vals)), "n": len(vals)},
                {"group": "latency", "metric": f"{col}_p50", "value": percentile(vals, 50), "n": len(vals)},
                {"group": "latency", "metric": f"{col}_p90", "value": percentile(vals, 90), "n": len(vals)},
                {"group": "latency", "metric": f"{col}_p95", "value": percentile(vals, 95), "n": len(vals)},
                {"group": "latency", "metric": f"{col}_p99", "value": percentile(vals, 99), "n": len(vals)},
            ]
        )
    return rows


def mean_metric_rows(detail_df: pd.DataFrame, metric_cols: Sequence[str], group: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for col in metric_cols:
        if col not in detail_df.columns:
            continue
        s = pd.to_numeric(detail_df[col], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            continue
        rows.append({"group": group, "metric": col, "value": float(valid.mean()), "n": int(valid.shape[0])})
    return rows


# ============================================================
# CORE EVALUATION
# ============================================================
def validate_core(core: Any) -> None:
    required = [
        "dense_search",
        "bm25_search",
        "query_uit_regulations",
        "rerank_documents",
        "retrieve_for_chat",
        "build_generation_context",
        "generate_uit_response",
    ]
    missing = [name for name in required if not hasattr(core, name)]
    if missing:
        raise AttributeError(f"ai_core thiếu API cần cho evaluation: {missing}")


def maybe_disable_core_debug(core: Any) -> None:
    for attr in ["DEBUG_STAGE_LOG", "DEBUG_RESULT", "DEBUG_SHOW_RETRIEVAL_TEXT", "DEBUG_SHOW_FINAL_CONTEXT"]:
        if hasattr(core, attr):
            setattr(core, attr, False)


def warm_up(core: Any, question: str, count: int) -> None:
    for i in range(count):
        print(f"🔥 Warm-up {i + 1}/{count}")
        try:
            reranked, _ = core.retrieve_for_chat(question, chat_history=[])
            core.generate_uit_response(question, reranked)
        except Exception as exc:
            print(f"⚠️ Warm-up lỗi: {exc}")
            break


def evaluate_one(core: Any, row: pd.Series, args: argparse.Namespace, ragas_bundle: Optional[RagasBundle]) -> Dict[str, Any]:
    question = safe_text(row[args.question_column])
    extractive = safe_text(row[args.extractive_column])
    abstractive = safe_text(row[args.abstractive_column])

    if not abstractive:
        # Không lý tưởng, nhưng cho phép benchmark tiếp nếu một row thiếu abstractive.
        abstractive = extractive

    evidence_units = split_evidence_units(extractive)

    # --------------------------------------------------------
    # Diagnostic retrieval stages (không dùng article/document)
    # --------------------------------------------------------
    dense_started = time.perf_counter()
    dense_results = core.dense_search(question, top_k=core.DENSE_TOP_K)
    dense_ms = (time.perf_counter() - dense_started) * 1000

    bm25_started = time.perf_counter()
    bm25_results = core.bm25_search(question, top_k=core.BM25_TOP_K)
    bm25_ms = (time.perf_counter() - bm25_started) * 1000

    rrf_k = max(args.rrf_eval_k, core.RRF_TOP_K, core.RERANK_CANDIDATE_TOP_K)
    rrf_started = time.perf_counter()
    rrf_results = core.query_uit_regulations(question, k=rrf_k)
    rrf_ms = (time.perf_counter() - rrf_started) * 1000

    rerank_candidates = rrf_results[: core.RERANK_CANDIDATE_TOP_K]
    rerank_started = time.perf_counter()
    reranked_all = core.rerank_documents(question, rerank_candidates, top_k=core.RERANK_CANDIDATE_TOP_K)
    rerank_ms = (time.perf_counter() - rerank_started) * 1000
    reranked_runtime = reranked_all[: core.RERANK_TOP_K]

    # --------------------------------------------------------
    # Production-like retrieval + generation latency
    # (retrieve_for_chat chạy đúng flow chatbot hiện tại)
    # --------------------------------------------------------
    e2e_started = time.perf_counter()

    retrieval_started = time.perf_counter()
    prod_reranked, rewritten_query = core.retrieve_for_chat(question, chat_history=[])
    retrieval_rerank_ms = (time.perf_counter() - retrieval_started) * 1000

    context_started = time.perf_counter()
    final_context, parent_candidates = core.build_generation_context(
        prod_reranked,
        max_parents=core.MAX_PARENTS,
        max_context_chars=core.MAX_CONTEXT_CHARS,
    )
    context_build_ms = (time.perf_counter() - context_started) * 1000

    generation_started = time.perf_counter()
    generated_answer = core.generate_uit_response(question, prod_reranked)
    generation_ms = (time.perf_counter() - generation_started) * 1000
    total_ms = (time.perf_counter() - e2e_started) * 1000

    # --------------------------------------------------------
    # Deterministic retrieval metrics
    # --------------------------------------------------------
    row_out: Dict[str, Any] = {
        "question": question,
        "extractive_answer": extractive,
        "abstractive_answer": abstractive,
        "generated_answer": generated_answer,
        "rewritten_query": rewritten_query,
        "evidence_unit_count": len(evidence_units),
        # Retain source CSV fields for inspection ONLY; never used for scoring.
        "csv_context_debug": safe_text(row.get(args.context_column, "")),
        "csv_article_debug": safe_text(row.get(args.article_column, "")),
        "csv_document_debug": safe_text(row.get(args.document_column, "")),
        "final_context": final_context,
        "dense_ms_diagnostic": dense_ms,
        "bm25_ms_diagnostic": bm25_ms,
        "rrf_ms_diagnostic": rrf_ms,
        "rerank_ms_diagnostic": rerank_ms,
        "retrieval_rerank_ms": retrieval_rerank_ms,
        "context_build_ms": context_build_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
        "generation_error": int(str(generated_answer).startswith("Lỗi kết nối Ollama:")),
    }

    stage_results = {
        "dense": dense_results,
        "bm25": bm25_results,
        "rrf": rrf_results,
        "phoranker": reranked_all,
    }

    for stage, results in stage_results.items():
        metrics = retrieval_metrics(
            results=results,
            extractive_answer=extractive,
            ks=args.ks,
            evidence_threshold=args.evidence_threshold,
            relevant_chunk_threshold=args.relevant_chunk_threshold,
        )
        row_out.update({f"{stage}_{k}": v for k, v in metrics.items()})

    final_recall, final_soft_cov, final_unit_covs = evidence_coverage(
        evidence_units,
        final_context,
        args.evidence_threshold,
    )
    row_out["final_context_evidence_recall"] = final_recall
    row_out["final_context_evidence_soft_coverage"] = final_soft_cov
    row_out["final_context_all_evidence_hit"] = float(final_recall >= 0.999999)
    row_out["final_context_evidence_coverages"] = json.dumps([round(x, 6) for x in final_unit_covs], ensure_ascii=False)

    # --------------------------------------------------------
    # Deterministic generation metrics
    # --------------------------------------------------------
    row_out.update(
        deterministic_generation_metrics(
            core=core,
            generated=generated_answer,
            abstractive_answer=abstractive,
            compute_semantic=not args.no_semantic,
        )
    )

    # Một metric trực tiếp cho biết output có giữ được evidence gốc hay không.
    out_ev_recall, out_ev_soft, _ = evidence_coverage(
        evidence_units,
        generated_answer,
        args.evidence_threshold,
    )
    row_out["answer_extractive_evidence_recall"] = out_ev_recall
    row_out["answer_extractive_evidence_soft_coverage"] = out_ev_soft

    # --------------------------------------------------------
    # RAGAS
    # Context Precision/Recall: dùng child contexts sau PhoRanker runtime.
    # Faithfulness: dùng final parent-expanded context thực sự gửi LLM.
    # Factual Correctness: dùng abstractive answer.
    # --------------------------------------------------------
    retrieved_contexts = contexts_from_results(prod_reranked)
    final_contexts = split_final_context(final_context)

    # Persist exact RAGAS inputs so Phase 2 can run on Kaggle
    # without importing ai_core or rerunning retrieval/generation.
    row_out["retrieved_contexts_json"] = json.dumps(
        list(retrieved_contexts), ensure_ascii=False
    )
    row_out["final_contexts_json"] = json.dumps(
        list(final_contexts), ensure_ascii=False
    )
    row_out["retrieved_context_count"] = len(retrieved_contexts)
    row_out["final_context_count"] = len(final_contexts)

    row_out.update(
        ragas_score_one(
            bundle=ragas_bundle,
            question=question,
            extractive_answer=extractive,
            abstractive_answer=abstractive,
            generated_answer=generated_answer,
            retrieved_contexts=retrieved_contexts,
            final_contexts=final_contexts,
        )
    )

    return row_out


def build_summary(detail_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    retrieval_cols = [
        c for c in detail_df.columns
        if any(c.startswith(prefix) for prefix in ["dense_", "bm25_", "rrf_", "phoranker_"])
        and not c.endswith("_ms_diagnostic")
        and ("hit_at_" in c or "precision_at_" in c or "evidence_recall_at_" in c or "evidence_soft_coverage_at_" in c or "ndcg_at_" in c or c.endswith("_mrr"))
    ]
    retrieval_cols += [
        "final_context_evidence_recall",
        "final_context_evidence_soft_coverage",
        "final_context_all_evidence_hit",
    ]

    generation_cols = [
        "answer_token_precision",
        "answer_token_recall",
        "answer_token_f1",
        "answer_rouge_l_f1",
        "answer_semantic_cosine",
        "numeric_precision",
        "numeric_recall",
        "numeric_f1",
        "answer_extractive_evidence_recall",
        "answer_extractive_evidence_soft_coverage",
    ]

    ragas_cols = [c for c in detail_df.columns if c.startswith("ragas_")]

    rows.extend(mean_metric_rows(detail_df, retrieval_cols, "retrieval"))
    rows.extend(mean_metric_rows(detail_df, generation_cols, "generation_deterministic"))
    rows.extend(mean_metric_rows(detail_df, ragas_cols, "ragas"))

    rows.extend(
        latency_summary(
            detail_df,
            [
                "retrieval_rerank_ms",
                "context_build_ms",
                "generation_ms",
                "total_ms",
                "dense_ms_diagnostic",
                "bm25_ms_diagnostic",
                "rrf_ms_diagnostic",
                "rerank_ms_diagnostic",
            ],
        )
    )

    if "generation_error" in detail_df.columns:
        rows.append(
            {
                "group": "reliability",
                "metric": "generation_error_rate",
                "value": float(pd.to_numeric(detail_df["generation_error"], errors="coerce").mean()),
                "n": len(detail_df),
            }
        )

    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.csv)

    required = [args.question_column, args.extractive_column, args.abstractive_column]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV thiếu cột bắt buộc: {missing}")

    # context/article/document không bắt buộc cho scoring; chỉ giữ để debug nếu có.
    df = df.dropna(subset=[args.question_column, args.extractive_column]).copy()
    df = df[df[args.question_column].astype(str).str.strip().ne("")]
    df = df[df[args.extractive_column].astype(str).str.strip().ne("")]

    if args.limit > 0:
        df = df.head(args.limit)

    print(f"⚙️ Import core: {args.core_module}")
    core = importlib.import_module(args.core_module)
    validate_core(core)
    maybe_disable_core_debug(core)

    print("=" * 88)
    print("UIT REGULATION RAG - DEEP EVALUATION")
    print("=" * 88)
    print(f"Samples              : {len(df)}")
    print("Gold retrieval        : extractive answer ONLY")
    print("Gold generation       : abstractive answer ONLY")
    print("document/article      : ignored for scoring")
    print(f"Evidence threshold    : {args.evidence_threshold}")
    print(f"Relevant chunk thresh : {args.relevant_chunk_threshold}")
    print(f"K values              : {args.ks}")
    print(f"RAGAS enabled         : {not args.no_ragas}")
    if not args.no_ragas:
        print(f"Judge                 : {args.judge_provider}/{args.judge_model}")

    if len(df) == 0:
        raise ValueError("Không còn sample hợp lệ sau khi lọc CSV.")

    if args.warmup > 0:
        warm_up(core, safe_text(df.iloc[0][args.question_column]), args.warmup)

    ragas_bundle = build_ragas_bundle(args)

    results: List[Dict[str, Any]] = []
    total = len(df)

    for ordinal, (source_index, row) in enumerate(df.iterrows(), start=1):
        q = safe_text(row[args.question_column])
        print(f"\n[{ordinal:03d}/{total:03d}] {q[:110]}")
        started = time.perf_counter()
        try:
            out = evaluate_one(core, row, args, ragas_bundle)
            out["source_index"] = source_index
            out["evaluation_exception"] = ""
        except Exception as exc:
            print(f"❌ Sample lỗi: {type(exc).__name__}: {exc}")
            out = {
                "source_index": source_index,
                "question": q,
                "extractive_answer": safe_text(row[args.extractive_column]),
                "abstractive_answer": safe_text(row[args.abstractive_column]),
                "evaluation_exception": f"{type(exc).__name__}: {exc}",
            }

        results.append(out)
        print(f"   done in {time.perf_counter() - started:.2f}s")

        # Checkpoint để không mất toàn bộ kết quả nếu job dài bị gián đoạn.
        if args.checkpoint_every > 0 and ordinal % args.checkpoint_every == 0:
            os.makedirs(args.output_dir, exist_ok=True)
            pd.DataFrame(results).to_csv(
                Path(args.output_dir) / "evaluation_detail_checkpoint.csv",
                index=False,
                encoding="utf-8-sig",
            )

    detail_df = pd.DataFrame(results)
    summary_df = build_summary(detail_df, args)

    os.makedirs(args.output_dir, exist_ok=True)
    detail_path = Path(args.output_dir) / "evaluation_detail.csv"
    summary_path = Path(args.output_dir) / "evaluation_summary.csv"
    config_path = Path(args.output_dir) / "evaluation_config.json"
    failures_path = Path(args.output_dir) / "evaluation_failures.csv"

    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    if "evaluation_exception" in detail_df.columns:
        detail_df[detail_df["evaluation_exception"].fillna("").astype(str).str.len() > 0].to_csv(
            failures_path, index=False, encoding="utf-8-sig"
        )
    else:
        pd.DataFrame().to_csv(failures_path, index=False, encoding="utf-8-sig")

    config = {
        "csv": str(args.csv),
        "core_module": args.core_module,
        "question_column": args.question_column,
        "extractive_column": args.extractive_column,
        "abstractive_column": args.abstractive_column,
        "context_column_debug_only": args.context_column,
        "article_column_debug_only": args.article_column,
        "document_column_debug_only": args.document_column,
        "document_used_for_scoring": False,
        "article_used_for_scoring": False,
        "context_used_as_gold": False,
        "evidence_threshold": args.evidence_threshold,
        "relevant_chunk_threshold": args.relevant_chunk_threshold,
        "ks": list(args.ks),
        "judge_provider": None if args.no_ragas else args.judge_provider,
        "judge_model": None if args.no_ragas else args.judge_model,
        "ragas_extended": bool(args.ragas_extended),
        "semantic_similarity": not args.no_semantic,
        "samples": len(df),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 88)
    print("SUMMARY")
    print("=" * 88)
    if not summary_df.empty:
        print(summary_df.to_string(index=False))
    else:
        print("Không có metric hợp lệ để tổng hợp.")

    print("\nOutput:")
    print(f"  Detail   : {detail_path}")
    print(f"  Summary  : {summary_path}")
    print(f"  Failures : {failures_path}")
    print(f"  Config   : {config_path}")


# ============================================================
# CLI
# ============================================================
def parse_ks(value: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    ks = tuple(sorted({int(p) for p in parts if int(p) > 0}))
    if not ks:
        raise argparse.ArgumentTypeError("--ks phải chứa ít nhất một số nguyên dương, ví dụ 1,3,5,8")
    return ks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Đánh giá retrieval + generation + latency cho UIT RAG. "
            "Gold chỉ dựa trên extractive answer và abstractive answer; document/article bị bỏ qua khi scoring."
        )
    )

    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--core-module", default=DEFAULT_CORE_MODULE)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 = toàn bộ test set")
    parser.add_argument("--warmup", type=int, default=1, help="Số request warm-up trước benchmark")
    parser.add_argument("--checkpoint-every", type=int, default=10)

    parser.add_argument("--question-column", default=QUESTION_COLUMN)
    parser.add_argument("--context-column", default=CONTEXT_COLUMN)
    parser.add_argument("--article-column", default=ARTICLE_COLUMN)
    parser.add_argument("--document-column", default=DOCUMENT_COLUMN)
    parser.add_argument("--extractive-column", default=EXTRACTIVE_COLUMN)
    parser.add_argument("--abstractive-column", default=ABSTRACTIVE_COLUMN)

    parser.add_argument("--ks", type=parse_ks, default=DEFAULT_KS, help="Ví dụ: 1,3,5,8")
    parser.add_argument("--rrf-eval-k", type=int, default=100)
    parser.add_argument("--evidence-threshold", type=float, default=DEFAULT_EVIDENCE_THRESHOLD)
    parser.add_argument("--relevant-chunk-threshold", type=float, default=DEFAULT_RELEVANT_CHUNK_THRESHOLD)
    parser.add_argument("--no-semantic", action="store_true", help="Tắt cosine similarity bằng embedding model của ai_core")

    parser.add_argument("--no-ragas", action="store_true", help="Chỉ chạy deterministic metrics + latency")
    parser.add_argument("--ragas-extended", action="store_true", help="Thêm FactualCorrectness precision + recall (tốn thêm judge calls)")
    parser.add_argument("--judge-provider", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--judge-model", default="qwen3:4b-instruct")
    parser.add_argument("--ollama-openai-base", default="http://localhost:11434")
    parser.add_argument("--openai-api-key", default=None)

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())