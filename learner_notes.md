# Learner Notes & Reflection

## 1. Deterministic Mapper Architecture
The deterministic mapper uses robust regex and keyword rules to accurately map natural language questions to canonical shapes and extract parameter slots safely without prompt injection risks.

## 2. Slot Extraction & Schema Alignment
Schema alignment and static vocabularies ensure that slot values map precisely to canonical database entities (e.g. capitalized cuisine and ingredient names) to prevent query failures and parameter missing errors.

## 3. Tier 3 LLM Integration & Safety
LLM-driven text-to-cypher translation requires strict allowlists, query validation, and parameterization to prevent destructive write operations or injection attacks.

## 4. Evaluation & Challenges
Automated evaluation validates exact result-set equivalence and robustness against adversarial and out-of-scope queries across the recipe knowledge graph.