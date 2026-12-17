# app/engines/ml/voice_lookup.py
"""
Push-to-Talk -> Qdrant lookup.

Takes the text Whisper returned (or the target the intent classifier pulled
out of it) and finds where the cameras last saw that object, searching the
`zone_cameras_embeddings` collection across all of the user's zones.

Two paths, decided by the Postgres `items` table:

1. **Registered item** (the text names one of the user's items):
   items.embedding (the item's CLIP vector) -> vector search over
   zone_cameras_embeddings (similarity >= VOICE_MIN_SIMILARITY) -> ranked by
   latest time and confidence.

2. **Not registered**: the words in the text are matched against the YOLO
   `label` payload field (with simple singular/plural variants) -> ranked by
   latest time and confidence. The reply tells the user the item isn't
   registered and asks them to register it for better results.

Both paths return the same result shape as the Objects Identified cards so the
frontend can render them in that panel.
"""
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

from .zone_camera_store import rank_sightings
from app.core.tracing import trace

VOICE_TOP_K = int(os.getenv("VOICE_TOP_K", "5"))
# Candidates pulled from the vector search before ranking by time/confidence.
VOICE_CANDIDATES = int(os.getenv("VOICE_CANDIDATES", "50"))
# Below this cosine similarity a crop isn't treated as the registered item.
VOICE_MIN_SIMILARITY = float(os.getenv("VOICE_MIN_SIMILARITY", "0.7"))
VOICE_LABEL_POINTS = int(os.getenv("VOICE_LABEL_POINTS", "200"))

_STOPWORDS = {
    "a", "an", "the", "my", "our", "your", "his", "her", "their", "its", "me", "i", "we", "you",
    "where", "wheres", "what", "whats", "which", "who", "is", "are", "was", "were", "be", "did",
    "do", "does", "have", "has", "had", "can", "could", "would", "will", "please", "find", "locate",
    "search", "look", "looking", "for", "see", "seen", "show", "tell", "help", "lost", "missing",
    "misplaced", "put", "left", "keep", "kept", "last", "time", "it", "them", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "from", "with", "and", "or", "some", "any",
    "again", "now", "today", "hey", "genie", "ok", "okay", "um", "uh", "so", "just", "go", "gone",
}


def normalize(text_in: str) -> str:
    """Lowercase, drop punctuation (keeps letters/digits/spaces), collapse whitespace."""
    t = re.sub(r"[^a-z0-9 ]+", " ", (text_in or "").lower().replace("'", ""))
    return re.sub(r"\s+", " ", t).strip()


def _variants(word: str) -> List[str]:
    """Naive singular/plural forms: keys<->key, glasses<->glass, batteries<->battery."""
    out = {word}
    if word.endswith("ies") and len(word) > 4:
        out.add(word[:-3] + "y")                      # batteries -> battery
    elif word.endswith(("sses", "xes", "ches", "shes")):
        out.add(word[:-2])                            # glasses -> glass
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        out.add(word[:-1])                            # keys -> key
    else:                                             # singular -> plural
        if word.endswith("y") and len(word) > 3 and word[-2] not in "aeiou":
            out.add(word[:-1] + "ies")
        elif word.endswith(("s", "x", "ch", "sh")):
            out.add(word + "es")
        else:
            out.add(word + "s")
    return [w for w in out if w]


def candidate_terms(text_in: str) -> List[str]:
    """
    Label candidates from free text: content words, adjacent pairs (YOLO has
    multi-word labels like "cell phone"), the whole cleaned phrase, each with
    plural/singular variants.
    """
    words = [w for w in normalize(text_in).split() if w not in _STOPWORDS]
    terms = set()
    if words:
        terms.add(" ".join(words))
    for a, b in zip(words, words[1:]):
        terms.add(f"{a} {b}")
    terms.update(words)
    out = set()
    for t in terms:
        parts = t.split()
        for v in _variants(parts[-1]):  # pluralise the head (last) word only
            out.add(" ".join(parts[:-1] + [v]))
    return sorted(out, key=len, reverse=True)


def subject_of(text_in: str) -> str:
    """The object being asked about, for messages: "where are my keys?" -> "keys"."""
    words = [w for w in normalize(text_in).split() if w not in _STOPWORDS]
    return " ".join(words) or (text_in or "").strip()


def _mentions(query_norm: str, name: str) -> bool:
    n = normalize(name)
    if not n:
        return False
    head = n.split()
    for v in _variants(head[-1]):
        phrase = " ".join(head[:-1] + [v])
        if re.search(rf"\b{re.escape(phrase)}\b", query_norm):
            return True
    return False


def find_registered_item(db, owner_id: int, *queries: str) -> Optional[Dict[str, Any]]:
    """
    The user's registered item named in the text (items.item_name or its YOLO
    object_class), preferring the longest (most specific) name, then the newest.
    """
    rows = db.execute(
        text("""SELECT id, item_name, object_class, embedding, home_zone_id, created_on
                FROM items WHERE owner_id = :u"""),
        {"u": owner_id},
    ).fetchall()
    best: Optional[Tuple[Tuple, Dict[str, Any]]] = None
    for q in queries:
        qn = normalize(q)
        if not qn:
            continue
        for r in rows:
            matched = [n for n in (r[1], r[2]) if n and _mentions(qn, n)]
            if not matched:
                continue
            key = (max(len(m) for m in matched), str(r[5] or ""))
            if best is None or key > best[0]:
                best = (key, {"id": r[0], "item_name": r[1], "object_class": r[2],
                              "embedding": r[3], "home_zone_id": r[4]})
        if best:
            return best[1]  # a match on the classifier target wins over the raw transcript
    return None


def _user_zones(db, owner_id: int) -> Dict[int, str]:
    rows = db.execute(text("SELECT id, name FROM zones WHERE user_id = :u"), {"u": owner_id}).fetchall()
    return {int(r[0]): r[1] for r in rows}


def _ago(ts: Optional[float]) -> str:
    if not ts:
        return "at an unknown time"
    s = max(0, int(time.time() - float(ts)))
    if s < 60:
        return "just now"
    if s < 3600:
        m = s // 60
        return f"{m} minute{'s' if m != 1 else ''} ago"
    if s < 86400:
        h = s // 3600
        return f"{h} hour{'s' if h != 1 else ''} ago"
    d = s // 86400
    return f"{d} day{'s' if d != 1 else ''} ago"


def _card(s: Dict[str, Any], zones: Dict[int, str]) -> Dict[str, Any]:
    from .qdrant_service import thumbnail_data_url
    return {
        "id": s["id"],
        "detection_id": s["id"],
        "name": s.get("label"),
        "label": s.get("label"),
        "confidence": s.get("confidence_score"),
        "similarity": s.get("similarity"),
        "camera_id": s.get("camera_id"),
        "zone_id": s.get("zone_id"),
        "zone_name": zones.get(s.get("zone_id")),
        "description": s.get("description"),
        "created_at": s.get("created_at"),
        "seen_ago": _ago(s.get("created_ts")),
        "rank_score": s.get("rank_score"),
        "image": thumbnail_data_url(s),
        "source": "qdrant",
    }


def _where(card: Dict[str, Any]) -> str:
    zone = card.get("zone_name") or f"zone {card.get('zone_id')}"
    conf = card.get("confidence")
    conf_txt = f", {conf * 100:.0f}% confidence" if isinstance(conf, (int, float)) else ""
    return f"in {zone} on camera {card.get('camera_id')} {card.get('seen_ago')}{conf_txt}"

@trace("item_lookup", "tool")
def lookup(db, owner_id: int, query: str, transcript: Optional[str] = None,
           zone_store: Any = None, top_k: int = VOICE_TOP_K) -> Dict[str, Any]:
    """
    Resolve a spoken query to camera sightings. Returns:
      {query, registered, item, mode, results, found, notice, message}
    `message` is written to be read aloud by TTS.
    """
    if zone_store is None:
        from .qdrant_service import get_zone_camera_store
        zone_store = get_zone_camera_store()

    query = (query or transcript or "").strip()
    zones = _user_zones(db, owner_id)
    zone_ids = list(zones)
    item = find_registered_item(db, owner_id, query, transcript or "")

    base = {"query": query, "registered": item is not None, "notice": None}

    # ---- 1. registered item: its embedding -> similar crops -------------------
    if item:
        name = item["item_name"]
        base["item"] = {"id": item["id"], "name": name, "object_class": item["object_class"]}
        sightings, mode = [], "embedding"
        vector = None
        try:
            vector = json.loads(item["embedding"]) if item["embedding"] else None
        except (TypeError, ValueError):
            vector = None
        if vector:
            sightings = zone_store.search_similar(vector, zone_ids, limit=VOICE_CANDIDATES,
                                                  score_threshold=VOICE_MIN_SIMILARITY)
        else:
            # Registered before embeddings were stored: fall back to its label.
            mode = "label"
            labels = candidate_terms(item["object_class"] or name)
            sightings = zone_store.recent_by_labels(labels, zone_ids, limit=VOICE_LABEL_POINTS)

        results = [_card(s, zones) for s in rank_sightings(sightings, top_k=top_k)]
        if results:
            msg = f"I last saw your {name} {_where(results[0])}."
            if len(results) > 1:
                msg += f" It was seen in {len(results)} places; they're shown under Objects Identified."
        else:
            msg = f"Your {name} is registered, but no camera in your zones has seen it yet."
        return {**base, "mode": mode, "results": results, "found": bool(results), "message": msg}

    # ---- 2. not registered: match the YOLO label ------------------------------
    labels = candidate_terms(query)
    sightings = zone_store.recent_by_labels(labels, zone_ids, limit=VOICE_LABEL_POINTS) if labels else []
    results = [_card(s, zones) for s in rank_sightings(sightings, top_k=top_k)]
    subject = subject_of(query) or "That"
    if results:
        label = results[0]["label"]
        notice = (f'"{subject}" is not a registered item, so these are camera sightings labelled '
                  f'"{label}". Register it from one of them for better results.')
        msg = (f"{subject} is not a registered item. The latest camera sighting labelled {label} was "
               f"{_where(results[0])}. Please register it for better results.")
    else:
        notice = (f'"{subject}" is not a registered item and no camera has seen anything labelled that yet. '
                  f"Register it once it shows up on a camera for better results.")
        msg = (f"I couldn't find {subject}. It is not a registered item, and no camera has seen "
               f"anything with that label yet. Please register it for better results.")
    return {**base, "item": None, "subject": subject, "mode": "label", "results": results, "found": bool(results),
            "notice": notice, "labels_tried": labels[:12], "message": msg}
