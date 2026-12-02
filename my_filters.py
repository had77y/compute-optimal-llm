"""
Vos filtres de sélection de données.
Chaque fonction a la signature (document, record) -> bool :
  - document : le texte du document (ou la conversation, pour du SFT)
  - record   : la ligne brute d'origine du dataset (champs listés par `prepare_data --list`)
  - retour   : True = garder le document, False = le jeter. Ne peut PAS modifier le texte.
"""


def confident_english(document, record):
    """Garde les pages FineWeb que le classifieur de langue juge être de l'anglais avec confiance."""
    return record["language_score"] > 0.9


def min_length(document, record):
    """Garde les documents d'au moins 200 tokens (évite les pages quasi vides ou cassées)."""
    return record.get("token_count", 0) >= 200


# -----------------------------------------------------------------------------
# Filtres "qualité" pour l'expérience de data filtering (fineweb / codeparrot / finemath)

from collections import Counter


def _is_repetitive(document, line_dup_threshold=0.3, top_ngram_threshold=0.3, n=4):
    """Heuristique style Gopher/FineWeb : trop de lignes dupliquées (menus, boilerplate répété),
    ou un même n-gram de mots qui domine le texte (spam / texte généré en boucle)."""
    lines = [l.strip() for l in document.splitlines() if l.strip()]
    if lines:
        dup_lines = len(lines) - len(set(lines))
        if dup_lines / len(lines) > line_dup_threshold:
            return True
    words = document.split()
    if len(words) >= n:
        ngrams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
        most_common_count = Counter(ngrams).most_common(1)[0][1]
        if most_common_count / len(ngrams) > top_ngram_threshold:
            return True
    return False


def fineweb_quality(document, record):
    """FineWeb : anglais avec confiance raisonnable, taille ni trop courte ni démesurée, pas répétitif."""
    if record.get("language_score", 0) < 0.7:
        return False
    token_count = record.get("token_count", 0)
    if token_count < 50 or token_count > 100_000:
        return False
    if _is_repetitive(document):
        return False
    return True


def codeparrot_comment_ratio(document, record):
    """CodeParrot : garde les fichiers Python avec une proportion de commentaires raisonnable
    (ni du code brut sans aucune explication, ni des fichiers qui ne sont presque que des commentaires)."""
    lines = document.splitlines()
    if not lines:
        return False
    comment_lines = sum(1 for l in lines if l.strip().startswith("#"))
    ratio = comment_lines / len(lines)
    return 0.01 <= ratio <= 0.8


def finemath_reasonable_length(document, record):
    """FineMath : pas de métadonnées de qualité disponibles (que `text`), donc on filtre juste
    les textes trop courts (pages cassées/vides) ou démesurément longs (probable bruit)."""
    length = len(document)
    return 200 <= length <= 200_000
