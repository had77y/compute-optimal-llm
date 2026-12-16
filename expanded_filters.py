# Reuse the TinyGSM quality heuristic on the expanded source corpus.
from tinygsm_filters import quality

def tinygsm_quality(document, record):
    # Reject malformed examples without interrupting dataset preparation.
    try:
        return quality(document)
    except (ValueError, TypeError, OverflowError, KeyError, IndexError, RecursionError):
        return False
