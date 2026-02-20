"""
data_generator.py — Synthetic Review Data Generator
Generates realistic Amazon/Yelp-style customer reviews for testing.
"""

import random
import json
from datetime import datetime, timedelta


SAMPLE_PRODUCTS = {
    "Wireless Bluetooth Headphones": {
        "positives": [
            "Amazing sound quality, crystal clear audio",
            "Battery life is incredible, lasts 30+ hours",
            "Very comfortable for long listening sessions",
            "Noise cancellation works like a charm",
            "Easy to pair with multiple devices",
            "Premium build quality, feels very durable",
            "The bass is deep and punchy",
            "Great value for the price",
            "Foldable design makes it very portable",
            "Microphone quality is excellent for calls",
        ],
        "negatives": [
            "Charging cable broke after just 2 weeks",
            "Ear cushions get uncomfortable after 2 hours",
            "Bluetooth connection drops occasionally",
            "Case feels cheap compared to headphones",
            "Touch controls are too sensitive",
            "No 3.5mm jack is disappointing",
            "Took forever to arrive",
            "Customer support was unhelpful",
            "Slightly tight fit for larger heads",
            "App is buggy and crashes often",
        ]
    },
    "Smart Coffee Maker": {
        "positives": [
            "Makes perfect coffee every single morning",
            "App control is intuitive and reliable",
            "Keeps coffee hot for hours without burning",
            "Very quiet operation",
            "Sleek modern design looks great on counter",
            "Programmable timer is a game changer",
            "Easy to clean and maintain",
            "Multiple brew strengths available",
            "Built-in grinder is convenient",
            "Energy efficient compared to old machine",
        ],
        "negatives": [
            "WiFi connectivity keeps disconnecting",
            "Carafe leaks a little when pouring",
            "Descaling process is overly complicated",
            "App requires account creation just to use",
            "Instruction manual is confusing",
            "Takes up too much counter space",
            "Water reservoir is hard to fill",
            "Customer service response was very slow",
            "Heating element failed after 6 months",
            "Price is too high for what you get",
        ]
    },
    "Running Shoes": {
        "positives": [
            "Incredibly comfortable right out of the box",
            "Great arch support for long runs",
            "Lightweight feel makes running effortless",
            "Excellent grip on both wet and dry surfaces",
            "True to size, fit perfectly",
            "Breathable material keeps feet cool",
            "Stylish design gets compliments",
            "Durable sole after 200+ miles",
            "Great cushioning for joint protection",
            "Fast shipping and well packaged",
        ],
        "negatives": [
            "Narrow toe box uncomfortable for wide feet",
            "Colors faded after a few washes",
            "Laces keep coming untied",
            "Insole wore out quickly",
            "Not suitable for trail running",
            "Runs small, size up",
            "Heel slippage is a problem",
            "No good support for overpronation",
            "Smell is hard to get rid of",
            "Return process was a nightmare",
        ]
    }
}

RATINGS = [1, 2, 3, 4, 5]
RATING_WEIGHTS = [0.05, 0.10, 0.15, 0.35, 0.35]

REVIEWER_NAMES = [
    "Sarah M.", "John D.", "Priya K.", "Mike R.", "Emma L.",
    "David W.", "Aisha B.", "Carlos G.", "Lily T.", "Omar S.",
    "Rachel P.", "James H.", "Nina F.", "Alex C.", "Zoe N.",
]

REVIEW_TEMPLATES = [
    "{pos}. However, {neg}. Overall {rating_word}.",
    "I bought this a month ago and {pos}. The only issue is {neg}.",
    "{rating_word} product! {pos}. {pos2}.",
    "Really disappointed. {neg}. Also {neg2}. The only positive is {pos}.",
    "{pos}. {pos2}. Minus one star because {neg}.",
    "Exactly what I needed! {pos}. Highly recommend.",
    "Don't buy this. {neg}. {neg2}. Complete waste of money.",
    "Mixed feelings. On one hand, {pos}. But {neg}.",
    "Perfect for my needs. {pos}. {pos2}. Five stars!",
    "It's okay. {pos} but {neg}. Nothing special.",
]

RATING_WORDS = {
    5: ["outstanding", "excellent", "fantastic", "amazing", "perfect"],
    4: ["good", "solid", "great", "very good", "nice"],
    3: ["okay", "decent", "average", "mixed", "acceptable"],
    2: ["disappointing", "below average", "poor", "mediocre", "lacking"],
    1: ["terrible", "awful", "horrible", "defective", "unacceptable"],
}


def generate_review(product_name: str, rating: int = None) -> dict:
    """Generate a single synthetic review for a product."""
    if product_name not in SAMPLE_PRODUCTS:
        product_name = random.choice(list(SAMPLE_PRODUCTS.keys()))

    data = SAMPLE_PRODUCTS[product_name]

    if rating is None:
        rating = random.choices(RATINGS, RATING_WEIGHTS)[0]

    rating_word = random.choice(RATING_WORDS[rating])

    positives = random.sample(data["positives"], k=min(3, len(data["positives"])))
    negatives = random.sample(data["negatives"], k=min(3, len(data["negatives"])))

    template = random.choice(REVIEW_TEMPLATES)

    # Fill template
    text = template.format(
        pos=positives[0],
        pos2=positives[1] if len(positives) > 1 else positives[0],
        neg=negatives[0],
        neg2=negatives[1] if len(negatives) > 1 else negatives[0],
        rating_word=rating_word
    )

    # Random date in last 2 years
    days_ago = random.randint(1, 730)
    date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")

    return {
        "id": f"REV-{random.randint(10000, 99999)}",
        "product": product_name,
        "reviewer": random.choice(REVIEWER_NAMES),
        "rating": rating,
        "date": date,
        "review_text": text,
        "verified_purchase": random.choice([True, True, True, False]),
        "helpful_votes": random.randint(0, 150),
    }


def generate_dataset(product_name: str = None, n: int = 50) -> list:
    """Generate a dataset of n reviews."""
    if product_name is None:
        product_name = random.choice(list(SAMPLE_PRODUCTS.keys()))

    reviews = []
    for _ in range(n):
        reviews.append(generate_review(product_name))

    return reviews


def get_available_products() -> list:
    return list(SAMPLE_PRODUCTS.keys())


def save_dataset(reviews: list, filepath: str):
    """Save reviews to JSON file."""
    with open(filepath, "w") as f:
        json.dump(reviews, f, indent=2)
    print(f"Saved {len(reviews)} reviews to {filepath}")


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    reviews = generate_dataset("Wireless Bluetooth Headphones", n=5)
    for r in reviews:
        print(f"[{r['rating']}★] {r['reviewer']}: {r['review_text']}")
        print()
