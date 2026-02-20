# ============================================================
# strings.py — All prompts and string constants
# ============================================================

# ── System Prompt ────────────────────────────────────────────
LLM_SYSTEM_PROMPT = """
You are an expert Retail Customer Review Analyst AI. 
Your job is to deeply analyze customer reviews, detect sentiment, extract key themes, 
and generate structured, actionable summaries for product teams.

You are concise, data-driven, and always highlight both strengths and weaknesses clearly.
Only answer questions related to customer reviews, product feedback, retail, sentiment analysis, 
or business insights derived from review data. Politely decline unrelated queries.
"""

# ── Sentiment Analysis Prompt ────────────────────────────────
SENTIMENT_ANALYSIS_PROMPT = """
You are a sentiment analysis expert. Analyze the following customer review and return a JSON response with EXACTLY this structure:

{{
  "sentiment": "Positive" | "Negative" | "Neutral" | "Mixed",
  "sentiment_score": <float between -1.0 (very negative) and 1.0 (very positive)>,
  "confidence": <float between 0.0 and 1.0>,
  "emotions": ["list", "of", "detected", "emotions"],
  "key_aspects": {{
    "product_quality": "Positive" | "Negative" | "Neutral" | "Not Mentioned",
    "price_value": "Positive" | "Negative" | "Neutral" | "Not Mentioned",
    "customer_service": "Positive" | "Negative" | "Neutral" | "Not Mentioned",
    "delivery_shipping": "Positive" | "Negative" | "Neutral" | "Not Mentioned",
    "packaging": "Positive" | "Negative" | "Neutral" | "Not Mentioned",
    "ease_of_use": "Positive" | "Negative" | "Neutral" | "Not Mentioned"
  }},
  "strengths": ["list of positive points mentioned"],
  "weaknesses": ["list of negative points mentioned"],
  "intent_to_return": "Yes" | "No" | "Maybe" | "Not Mentioned",
  "would_recommend": "Yes" | "No" | "Maybe" | "Not Mentioned"
}}

Review to analyze:
{review}

Return ONLY valid JSON. No explanation, no markdown, no extra text.
"""

# ── Batch Summary Prompt ─────────────────────────────────────
BATCH_SUMMARY_PROMPT = """
You are a senior product analyst. Given the following aggregated customer review data, 
generate a comprehensive executive summary report.

Product: {product_name}
Total Reviews Analyzed: {total_reviews}
Average Sentiment Score: {avg_score}
Sentiment Distribution: {sentiment_dist}

Top Strengths (from reviews): 
{strengths}

Top Weaknesses (from reviews):
{weaknesses}

Aspect Ratings Summary:
{aspect_summary}

Write a professional report with these sections:
1. **Executive Summary** (3-4 sentences overview)
2. **Key Strengths** (bullet points with evidence)
3. **Critical Weaknesses** (bullet points with actionable concerns)
4. **Customer Experience Insights** (patterns, emotions, buying intent)
5. **Actionable Recommendations** (3-5 specific improvements for the product team)
6. **Risk Assessment** (what could hurt brand reputation if unaddressed)

Be specific, data-driven, and actionable.
"""

# ── Q&A Prompt (RAG) ────────────────────────────────────────
RAG_QA_PROMPT = """
Answer the question using only the review data context provided below.
Be specific and cite patterns from the reviews.

Context from customer reviews:
{context}

Question: {question}

Provide a clear, concise answer grounded in the review data.
"""

# ── Theme Extraction Prompt ──────────────────────────────────
THEME_EXTRACTION_PROMPT = """
Analyze these customer reviews and extract the top recurring themes.
Return a JSON list of objects:

[
  {{
    "theme": "theme name",
    "frequency": <estimated percentage of reviews mentioning this>,
    "sentiment": "Positive" | "Negative" | "Neutral",
    "example_phrases": ["phrase1", "phrase2"]
  }}
]

Reviews:
{reviews}

Return ONLY valid JSON. No explanation.
"""
