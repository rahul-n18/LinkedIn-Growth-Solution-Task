

"""Prototype analysis for Klarna's AI for Climate Resilience LinkedIn post."""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "post_klarna.json"
OUTPUT_DIR = ROOT_DIR / "outputs"


POSITIVE_TERMS = {
    "proud",
    "excited",
    "support",
    "positive",
    "thrive",
    "well",
    "glad",
    "important",
    "awesome",
    "cool",
}
NEGATIVE_TERMS = {
    "risk",
    "vulnerable",
    "affected",
    "change",
    "dang",
}


ICP_KEYWORDS = {
    "climate",
    "resilience",
    "ai",
    "sustainability",
    "policy",
    "environment",
    "adaptation",
    "community",
    "impact",
}


CTA_KEYWORDS = {
    "apply",
    "find out",
    "support",
    "we want to hear",
    "grants",
}


@dataclass
class PostMetrics:
    reactions_total: int
    comments_count: int
    reposts_count: int


@dataclass
class AudienceMember:
    name: str
    headline: str
    affiliation: Optional[str]
    comment: str
    reactions: int


def load_post_data(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"LinkedIn post data not found at {path}")
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def tokenize_sentences(text: str) -> List[str]:
    sentences = [s.strip() for s in re.split(r"[.!?]+\s*", text) if s.strip()]
    return sentences or [text.strip()]


def extract_hashtags(text: str) -> List[str]:
    return re.findall(r"#\w+", text)


def extract_emojis(text: str) -> List[str]:
    emojis: List[str] = []
    for char in text:
        if char in {"\u200d", "\ufe0f"}:  # skip zero-width joiner & variation selector
            continue
        category = unicodedata.category(char)
        name = unicodedata.name(char, "")
        if (category in {"So", "Sk"} and ord(char) > 1000) or "EMOJI" in name:
            emojis.append(char)
    return emojis


def compute_sentiment(text: str) -> Tuple[float, float, str]:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return 0.0, 0.0, "neutral"
    pos_hits = sum(1 for t in tokens if t in POSITIVE_TERMS)
    neg_hits = sum(1 for t in tokens if t in NEGATIVE_TERMS)
    polarity = (pos_hits - neg_hits) / max(len(tokens), 1)
    subjectivity = (pos_hits + neg_hits) / max(len(tokens), 1)

    if polarity > 0.1:
        label = "positive"
    elif polarity < -0.1:
        label = "negative"
    else:
        label = "neutral"
    return polarity, subjectivity, label


def score_length(word_count: int) -> float:
    sweet_spot = (150, 250)
    if sweet_spot[0] <= word_count <= sweet_spot[1]:
        return 1.0
    if word_count < sweet_spot[0]:
        return max(word_count / sweet_spot[0], 0.2)
    return max((sweet_spot[1] / word_count), 0.2)


def compute_performance_score(metrics: PostMetrics, sentiment: float, word_count: int, has_cta: bool) -> Tuple[float, str]:
    engagement_total = metrics.reactions_total + metrics.comments_count + metrics.reposts_count
    engagement_norm = min(math.log1p(engagement_total) / math.log1p(200), 1.0)
    sentiment_norm = (sentiment + 1) / 2
    length_norm = score_length(word_count)
    cta_bonus = 1.0 if has_cta else 0.4
    score = 0.35 * engagement_norm + 0.25 * sentiment_norm + 0.25 * length_norm + 0.15 * cta_bonus
    if score >= 0.75:
        tier = "high"
    elif score >= 0.5:
        tier = "medium"
    else:
        tier = "low"
    return score, tier


def infer_role_function(headline: str) -> str:
    headline_lower = headline.lower()
    mapping = {
        "sustain": "Sustainability & ESG",
        "climate": "Climate & Environment",
        "product": "Product & Marketing",
        "marketing": "Product & Marketing",
        "policy": "Policy & Governance",
        "consult": "Consulting & Advisory",
        "research": "Research & Academia",
        "student": "Research & Academia",
        "privacy": "Cybersecurity & Compliance",
        "security": "Cybersecurity & Compliance",
        "company page": "Corporate/Brand",
    }
    for keyword, role in mapping.items():
        if keyword in headline_lower:
            return role
    return "General Professional"


def infer_seniority(headline: str) -> str:
    headline_lower = headline.lower()
    if "senior" in headline_lower or "leader" in headline_lower or "head" in headline_lower:
        return "Senior"
    if "manager" in headline_lower or "consultant" in headline_lower:
        return "Mid"
    if "student" in headline_lower or "fellow" in headline_lower:
        return "Early"
    if "company page" in headline_lower:
        return "Brand"
    return "Open"


def infer_company_type(name: str, headline: str, affiliation: Optional[str]) -> str:
    text = " ".join(filter(None, [name, headline, affiliation or ""])).lower()
    if "klarna" in text:
        return "Corporate Fintech"
    if "company page" in text:
        return "Company Page"
    if "consult" in text or "advisor" in text:
        return "Consulting"
    if "research" in text or "student" in text:
        return "Research/Academia"
    if "saaS" in text or "startup" in text or "com" in name.lower():
        return "Startup/Scaleup"
    return "Other"


def score_icp_alignment(role: str, seniority: str, company_type: str, headline: str) -> Dict[str, float]:
    headline_lower = headline.lower()
    keyword_hits = sum(1 for kw in ICP_KEYWORDS if kw in headline_lower)
    role_match = 1.0 if role in {"Sustainability & ESG", "Climate & Environment", "Policy & Governance"} else 0.6 if role == "Product & Marketing" else 0.4
    seniority_weight = {"Senior": 1.0, "Mid": 0.8, "Open": 0.6, "Early": 0.5, "Brand": 0.7}.get(seniority, 0.6)
    company_weight = {"Corporate Fintech": 0.7, "Company Page": 0.6, "Consulting": 0.8, "Research/Academia": 0.9, "Startup/Scaleup": 1.0, "Other": 0.5}.get(company_type, 0.5)
    keyword_weight = min(keyword_hits / 3, 1.0)
    relevance_score = round(mean([role_match, seniority_weight, company_weight, (0.5 + 0.5 * keyword_weight)]), 3)
    if relevance_score >= 0.8:
        tier = "Core ICP"
    elif relevance_score >= 0.6:
        tier = "High Potential"
    else:
        tier = "Peripheral"
    return {"score": relevance_score, "tier": tier, "keyword_hits": keyword_hits}


def analyze_post(post_data: Dict) -> Dict:
    text = post_data["post_text"].strip()
    sentences = tokenize_sentences(text)
    words = re.findall(r"[\w']+", text)
    hashtags = extract_hashtags(text)
    emojis = extract_emojis(text)
    polarity, subjectivity, sentiment_label = compute_sentiment(text)
    has_cta = any(keyword in text.lower() for keyword in CTA_KEYWORDS)
    metrics = PostMetrics(
        reactions_total=post_data["metrics"]["reactions_total"],
        comments_count=post_data["metrics"]["comments_count"],
        reposts_count=post_data["metrics"]["reposts_count"],
    )
    perf_score, perf_tier = compute_performance_score(metrics, polarity, len(words), has_cta)
    return {
        "post_id": post_data["post_id"],
        "author": post_data["author"]["name"],
        "word_count": len(words),
        "char_count": len(text),
        "sentence_count": len(sentences),
        "avg_sentence_length": round(len(words) / max(len(sentences), 1), 2),
        "emoji_count": len(emojis),
        "emojis": " ".join(emojis),
        "hashtags": ",".join(hashtags),
        "cta_present": has_cta,
        "sentiment_score": round(polarity, 3),
        "sentiment_subjectivity": round(subjectivity, 3),
        "sentiment_label": sentiment_label,
        "performance_score": round(perf_score, 3),
        "performance_tier": perf_tier,
        "engagement_total": metrics.reactions_total + metrics.comments_count + metrics.reposts_count,
        "reactions_total": metrics.reactions_total,
        "comments_count": metrics.comments_count,
        "reposts_count": metrics.reposts_count,
    }


def analyze_audience(post_data: Dict) -> List[Dict]:
    audience = []
    for member in post_data.get("audience_samples", []):
        details = AudienceMember(
            name=member["name"],
            headline=member.get("headline", ""),
            affiliation=member.get("affiliation"),
            comment=member.get("comment", ""),
            reactions=member.get("reactions", 0),
        )
        role = infer_role_function(details.headline)
        seniority = infer_seniority(details.headline)
        company_type = infer_company_type(details.name, details.headline, details.affiliation)
        icp = score_icp_alignment(role, seniority, company_type, details.headline)
        audience.append(
            {
                "name": details.name,
                "headline": details.headline,
                "affiliation": details.affiliation or "",
                "role_cluster": role,
                "seniority_band": seniority,
                "company_type": company_type,
                "comment_summary": details.comment,
                "comment_length": len(details.comment.split()),
                "reactions": details.reactions,
                "icp_score": icp["score"],
                "icp_tier": icp["tier"],
                "keyword_hits": icp["keyword_hits"],
            }
        )
    return audience


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, post_features: Dict, audience_rows: List[Dict]) -> None:
    summary = {
        "post": post_features,
        "audience_insights": {
            "total_samples": len(audience_rows),
            "icp_tiers": {
                tier: sum(1 for row in audience_rows if row["icp_tier"] == tier)
                for tier in {"Core ICP", "High Potential", "Peripheral"}
            },
            "top_roles": sorted(
                (
                    (cluster, sum(1 for row in audience_rows if row["role_cluster"] == cluster))
                    for cluster in {row["role_cluster"] for row in audience_rows}
                ),
                key=lambda item: item[1],
                reverse=True,
            ),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)


def main() -> None:
    print("Loading post data...", flush=True)
    post_data = load_post_data(DATA_PATH)
    print("Analyzing post features...", flush=True)
    post_features = analyze_post(post_data)
    print("Analyzing audience...", flush=True)
    audience_rows = analyze_audience(post_data)
    print("Writing outputs...", flush=True)
    write_csv(OUTPUT_DIR / "post_features.csv", [post_features])
    write_csv(OUTPUT_DIR / "audience_relevance.csv", audience_rows)
    write_summary(OUTPUT_DIR / "post_summary.json", post_features, audience_rows)

    print("Analysis complete.", flush=True)
    print(f"Post features → {OUTPUT_DIR / 'post_features.csv'}", flush=True)
    print(f"Audience relevance → {OUTPUT_DIR / 'audience_relevance.csv'}", flush=True)
    print(f"Summary → {OUTPUT_DIR / 'post_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

