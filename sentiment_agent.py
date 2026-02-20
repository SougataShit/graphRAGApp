"""
sentiment_agent.py — Core Sentiment Analysis Engine
Handles per-review analysis, batch processing, theme extraction, and report generation.
"""

import json
import os
import re
from typing import List, Dict, Any
from collections import Counter, defaultdict

import strings
from llm import llm_call, llm_call_json


# ============================================================
# 1. SINGLE REVIEW SENTIMENT ANALYSIS
# ============================================================

def analyze_review(review_text: str) -> Dict[str, Any]:
    """
    Analyze a single customer review for sentiment, aspects, and key signals.
    Returns structured JSON result.
    """
    prompt = strings.SENTIMENT_ANALYSIS_PROMPT.format(review=review_text)
    try:
        result = llm_call_json(prompt)
        result["review_text"] = review_text
        return result
    except ValueError as e:
        # Fallback: return neutral result on parse failure
        print(f"[WARN] JSON parse error: {e}")
        return {
            "sentiment": "Neutral",
            "sentiment_score": 0.0,
            "confidence": 0.0,
            "emotions": [],
            "key_aspects": {},
            "strengths": [],
            "weaknesses": [],
            "intent_to_return": "Not Mentioned",
            "would_recommend": "Not Mentioned",
            "review_text": review_text,
            "error": str(e)
        }


# ============================================================
# 2. BATCH ANALYSIS
# ============================================================

def analyze_batch(reviews: List[Dict], progress_callback=None) -> List[Dict]:
    """
    Analyze a batch of reviews. Each review dict must have 'review_text'.
    Optionally calls progress_callback(i, total) after each review.
    """
    results = []
    total = len(reviews)

    for i, review in enumerate(reviews):
        text = review.get("review_text", "")
        analysis = analyze_review(text)

        # Merge original metadata with analysis
        merged = {**review, **analysis}
        results.append(merged)

        if progress_callback:
            progress_callback(i + 1, total)

    return results


# ============================================================
# 3. AGGREGATED METRICS
# ============================================================

def compute_metrics(analyzed_reviews: List[Dict]) -> Dict[str, Any]:
    """
    Compute aggregated performance metrics from analyzed reviews.
    """
    if not analyzed_reviews:
        return {}

    total = len(analyzed_reviews)
    sentiments = [r.get("sentiment", "Neutral") for r in analyzed_reviews]
    scores = [r.get("sentiment_score", 0.0) for r in analyzed_reviews]
    ratings = [r.get("rating", 3) for r in analyzed_reviews if "rating" in r]

    # Sentiment distribution
    sentiment_dist = dict(Counter(sentiments))

    # Aspect analysis
    aspect_totals = defaultdict(lambda: defaultdict(int))
    aspect_keys = ["product_quality", "price_value", "customer_service",
                   "delivery_shipping", "packaging", "ease_of_use"]

    for r in analyzed_reviews:
        aspects = r.get("key_aspects", {})
        for key in aspect_keys:
            val = aspects.get(key, "Not Mentioned")
            aspect_totals[key][val] += 1

    # Top strengths & weaknesses
    all_strengths = []
    all_weaknesses = []
    for r in analyzed_reviews:
        all_strengths.extend(r.get("strengths", []))
        all_weaknesses.extend(r.get("weaknesses", []))

    # Recommendation intent
    recommend_counts = Counter(r.get("would_recommend", "Not Mentioned") for r in analyzed_reviews)
    return_counts    = Counter(r.get("intent_to_return", "Not Mentioned")  for r in analyzed_reviews)

    return {
        "total_reviews": total,
        "avg_sentiment_score": round(sum(scores) / total, 3) if scores else 0,
        "avg_star_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "sentiment_distribution": sentiment_dist,
        "sentiment_pct": {k: round(v / total * 100, 1) for k, v in sentiment_dist.items()},
        "aspect_analysis": {k: dict(v) for k, v in aspect_totals.items()},
        "top_strengths": _top_phrases(all_strengths, n=10),
        "top_weaknesses": _top_phrases(all_weaknesses, n=10),
        "would_recommend": dict(recommend_counts),
        "intent_to_return": dict(return_counts),
    }


def _top_phrases(phrases: List[str], n: int = 10) -> List[str]:
    """Return top N most common phrases (deduped by lowercase)."""
    seen = {}
    for p in phrases:
        key = p.lower().strip()
        if key not in seen:
            seen[key] = p
    return list(seen.values())[:n]


# ============================================================
# 4. EXECUTIVE SUMMARY REPORT
# ============================================================

def generate_summary_report(product_name: str, metrics: Dict) -> str:
    """
    Generate a full executive summary report using the LLM.
    """
    prompt = strings.BATCH_SUMMARY_PROMPT.format(
        product_name=product_name,
        total_reviews=metrics.get("total_reviews", 0),
        avg_score=metrics.get("avg_sentiment_score", 0),
        sentiment_dist=json.dumps(metrics.get("sentiment_distribution", {})),
        strengths="\n- ".join(metrics.get("top_strengths", [])),
        weaknesses="\n- ".join(metrics.get("top_weaknesses", [])),
        aspect_summary=json.dumps(metrics.get("aspect_analysis", {}), indent=2)
    )
    return llm_call(prompt)


# ============================================================
# 5. THEME EXTRACTION
# ============================================================

def extract_themes(reviews: List[Dict], max_reviews: int = 20) -> List[Dict]:
    """
    Extract recurring themes from a collection of reviews.
    Uses up to max_reviews to stay within token limits.
    """
    sample = reviews[:max_reviews]
    combined = "\n---\n".join(r.get("review_text", "") for r in sample)

    prompt = strings.THEME_EXTRACTION_PROMPT.format(reviews=combined)
    try:
        return llm_call_json(prompt)
    except ValueError:
        return []


# ============================================================
# 6. RAG-STYLE Q&A
# ============================================================

def answer_question_from_reviews(question: str, reviews: List[Dict], k: int = 10) -> str:
    """
    Answer a question using review texts as context (simple RAG without vector DB).
    Selects the most recent/relevant reviews as context.
    """
    context_reviews = reviews[:k]
    context = "\n---\n".join(
        f"[{r.get('rating', '?')}★ | {r.get('sentiment', '?')}] {r.get('review_text', '')}"
        for r in context_reviews
    )
    prompt = strings.RAG_QA_PROMPT.format(context=context, question=question)
    return llm_call(prompt)


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_dataset

    print("Generating 5 sample reviews...")
    reviews = generate_dataset("Wireless Bluetooth Headphones", n=5)

    print("Analyzing reviews...")
    results = analyze_batch(reviews, progress_callback=lambda i, t: print(f"  [{i}/{t}]"))

    metrics = compute_metrics(results)
    print("\n📊 Metrics:")
    print(json.dumps(metrics, indent=2))
