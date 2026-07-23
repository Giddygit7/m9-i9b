"""Intent classifier — map NL question to a canonical ShapeId.

This file is your responsibility. Read the 15 supported shapes in
`shapes.ShapeId` and `shapes.CANONICAL_CYPHER`, then implement
`detect_shape` so that each of the 15 canonical eval questions in
`data/eval_questions.jsonl` is classified to the gold shape, and
adversarial / off-template questions return None.
"""

import re
from .shapes import ShapeId


def detect_shape(question: str) -> ShapeId | None:
    q = question.lower()

    hierarchical_cuisines = ["asian", "chinese", "world", "european", "latin american"]
    direct_cuisines = [
        "italian", "sichuan", "mexican", "thai", "indian", "japanese", 
        "french", "greek", "spanish", "moroccan", "ethiopian", 
        "vietnamese", "korean", "cajun", "middle eastern", "caribbean"
    ]

    # 1. Negation: Q14
    if "but not" in q or "without" in q:
        return ShapeId.Q14

    # 2. Ranked by popularity: Q9
    if "ranked by popularity" in q or "most popular" in q:
        return ShapeId.Q9

    # 3. Prep time under N minutes: Q10
    if "under" in q and ("minute" in q or "minutes" in q):
        return ShapeId.Q10

    # 4. Optional technique: Q15 (Must check BEFORE Q1 since Q1 checks 'with')
    if "optionally tagged" in q:
        return ShapeId.Q15

    # 5. Authors of a cuisine: Q12
    if "authors of" in q:
        return ShapeId.Q12

    # 6. Ingredients used in a cuisine: Q11
    if "ingredients used in" in q:
        return ShapeId.Q11

    # 7. Ingredient hierarchy / subtype: Q13
    if "or any subtype" in q or "or any kind" in q:
        return ShapeId.Q13

    # 8. Conjunction Author + Ingredient: Q8
    if ("by " in q or "author" in q) and ("use" in q or "with" in q):
        return ShapeId.Q8

    # 9. Conjunction Hierarchical Cuisine + Ingredient: Q6
    is_hierarchical = any(c in q for c in hierarchical_cuisines)
    if ("use" in q or "with" in q) and is_hierarchical:
        return ShapeId.Q6

    # 10. Conjunction Direct Cuisine + Ingredient: Q5
    is_cuisine = any(c in q for c in direct_cuisines) or is_hierarchical
    if ("use" in q or "with" in q) and is_cuisine:
        return ShapeId.Q5

    # 11. Single-hop technique: Q7
    if "require" in q or "technique" in q:
        return ShapeId.Q7

    # 12. Single-hop ingredient: Q1
    if "use " in q or "with " in q:
        return ShapeId.Q1

    # 13. Single-hop author: Q2
    if "by author" in q or re.search(r"\bby\s+[A-Z]", question):
        return ShapeId.Q2

    # 14. Hierarchical cuisine alone: Q4
    if is_hierarchical:
        return ShapeId.Q4

    # 15. Direct cuisine alone: Q3
    if any(c in q for c in direct_cuisines):
        return ShapeId.Q3

    return None