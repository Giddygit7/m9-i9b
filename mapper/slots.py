"""Slot extraction — fill the named slots a shape's Cypher template needs.

Each shape in `shapes.CANONICAL_CYPHER` carries `$param` placeholders.
Your `extract_slots(question, shape)` returns a dict whose keys are the
parameter names the template expects, e.g.:

  ShapeId.Q1 → {"ingredient": "ginger"}
  ShapeId.Q5 → {"cuisine": "Sichuan", "ingredient": "ginger"}
  ShapeId.Q9 → {"cuisine": "Italian"}
  ShapeId.Q10 → {"max_minutes": 30}
  ShapeId.Q14 → {"ingredient": "ginger", "exclude_ingredient": "garlic"}

See `data/eval_questions.jsonl` for the gold (question_text, shape, slots)
triples used by the autograder.
"""

import re
import spacy
from .shapes import ShapeId

# Load spaCy model for NER
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None

CUISINES_MAP = {
    "asian": "Asian",
    "chinese": "Chinese",
    "world": "World",
    "european": "European",
    "latin american": "Latin American",
    "italian": "Italian",
    "sichuan": "Sichuan",
    "mexican": "Mexican",
    "thai": "Thai",
    "indian": "Indian",
    "japanese": "Japanese",
    "french": "French",
    "greek": "Greek",
    "spanish": "Spanish",
    "moroccan": "Moroccan",
    "ethiopian": "Ethiopian",
    "vietnamese": "Vietnamese",
    "korean": "Korean",
    "cajun": "Cajun",
    "middle eastern": "Middle Eastern",
    "caribbean": "Caribbean"
}

KNOWN_INGREDIENTS = [
    "ginger", "garlic", "soy sauce", "chicken", "beef", "pork", "shrimp",
    "tofu", "rice", "noodles", "tomato", "cheese", "mushroom", "onion",
    "bell pepper", "chili", "cilantro", "lime", "lemon", "coconut milk",
    "sesame oil", "fish sauce", "basil", "mint", "peanuts", "scallion", "peppercorn"
]

KNOWN_TECHNIQUES = [
    "wok", "roast", "grill", "fry", "steam", "bake", "saute", "boil",
    "baking", "grilling", "frying", "roasting", "steaming", "braising", "blanching", "sautéing"
]


def _extract_cuisine(text: str) -> str | None:
    t_lower = text.lower()
    for key in sorted(CUISINES_MAP.keys(), key=len, reverse=True):
        if key in t_lower:
            return CUISINES_MAP[key]
    return None


def _extract_ingredient(text: str) -> str | None:
    t_lower = text.lower()
    for ing in KNOWN_INGREDIENTS:
        if ing in t_lower:
            return ing
    match = re.search(r"(?:use|with|using)\s+([a-zA-Z\s]+?)(?:\s+or\s+any|\s*$)", t_lower)
    if match:
        return match.group(1).strip()
    match2 = re.search(r"([a-zA-Z]+)\s+or\s+any\s+(?:subtype|kind)", t_lower)
    if match2:
        return match2.group(1).strip()
    return None


def _extract_author(question: str) -> str | None:
    if nlp is not None:
        doc = nlp(question)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text
    match = re.search(r"\bby\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", question)
    if match:
        return match.group(1).strip()
    return None


def _extract_technique(text: str) -> str | None:
    t_lower = text.lower()
    for tech in KNOWN_TECHNIQUES:
        if tech in t_lower:
            return tech
    match = re.search(r"(?:tagged\s+with|require)\s+([a-zA-Z]+)", t_lower)
    if match:
        return match.group(1).strip()
    return None


def extract_slots(question: str, shape: ShapeId) -> dict:
    slots = {}

    if shape in (ShapeId.Q1, ShapeId.Q13):
        ing = _extract_ingredient(question)
        if ing:
            slots["ingredient"] = ing

    elif shape == ShapeId.Q2:
        author = _extract_author(question)
        if author:
            slots["author"] = author

    elif shape in (ShapeId.Q3, ShapeId.Q4, ShapeId.Q9, ShapeId.Q11, ShapeId.Q12):
        cuisine = _extract_cuisine(question)
        if cuisine:
            slots["cuisine"] = cuisine

    elif shape in (ShapeId.Q5, ShapeId.Q6):
        cuisine = _extract_cuisine(question)
        ing = _extract_ingredient(question)
        if cuisine:
            slots["cuisine"] = cuisine
        if ing:
            slots["ingredient"] = ing

    elif shape in (ShapeId.Q7, ShapeId.Q15):
        tech = _extract_technique(question)
        if tech:
            slots["technique"] = tech

    elif shape == ShapeId.Q8:
        author = _extract_author(question)
        ing = _extract_ingredient(question)
        if author:
            slots["author"] = author
        if ing:
            slots["ingredient"] = ing

    elif shape == ShapeId.Q10:
        match = re.search(r"under\s+(\d+)\s*minute", question.lower())
        if match:
            slots["max_minutes"] = int(match.group(1))

    elif shape == ShapeId.Q14:
        parts = re.split(r"but not|without", question.lower())
        if len(parts) >= 2:
            ing1 = _extract_ingredient(parts[0])
            ing2 = _extract_ingredient(parts[1])
            if ing1:
                slots["ingredient"] = ing1
            if ing2:
                slots["exclude_ingredient"] = ing2

    return slots