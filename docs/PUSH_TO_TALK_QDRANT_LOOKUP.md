# Push to Talk → Qdrant Lookup

What happens after the user presses **Push to Talk** on the Zone Inventory
page: how the Whisper transcript is used to search the Qdrant
`zone_cameras_embeddings` collection, and how the results appear under
**Objects Identified**.

This builds on [QDRANT_ZONE_INTEGRATION.md](QDRANT_ZONE_INTEGRATION.md), which
covers how stream sightings get into `zone_cameras_embeddings` and how items
are registered.

---

## 1. Requirements covered

| # | When the spoken text… | What happens |
|---|---|---|
| 1 | names an item **already registered** (Postgres `items`) | The item's embedding is read from `items.embedding` and used to search `zone_cameras_embeddings`. Results are ranked by **latest time and confidence** and shown under Objects Identified. |
| 2 | does **not** name a registered item | `zone_cameras_embeddings` is searched by YOLO **label**, ranked by **latest time and confidence**, and shown under Objects Identified. The user is told it isn't a registered item and asked to register it for better results. |

---

## 2. Flow

```
Push to Talk (useAudioWS.js) ── webm blob ──► WS /ws/audio?token=<JWT>
                                                 │ 1. JWT verified (invalid → closed, code 1008)
                                                 │ 2. Whisper transcript
                                                 │ 3. QueryClassifier (Ollama): intent + target
                                                 │ 4. intent locate/general → voice_lookup.lookup()
                                                 ▼
                         Postgres items (owner_id = user): does the text name an item?
                              │ yes                                   │ no
                              ▼                                       ▼
        items.embedding ──► vector search              words in the text ──► label filter
        zone_cameras_embeddings                        zone_cameras_embeddings
        (user's zones, similarity ≥ 0.7)              (user's zones, newest first)
                              └──────────────┬────────────────────────┘
                                             ▼
                rank_sightings(): latest time + confidence, one per (zone, camera), top 5
                                             ▼
        {"transcript", "intent", "response": <spoken message>, "lookup": {...}}
                                             ▼
        ZoneInventoryDashboard: Objects Identified → "Voice: <item>" mode,
        "not registered" notice, Genie reads the message aloud (TTS)
```

---

## 3. Step by step

### 3.1 Authentication (fixed)

`/ws/audio` used to accept **any** non-empty token without checking it. The
lookup reads a user's items and zones, so the socket now verifies the JWT with
`decode_token_optional()` (new, in `core/security.py`) and closes with code
1008 if the token is missing, invalid or expired. `/ws/vision` uses the same
helper.

### 3.2 What text is searched

- Intent `locate` → the classifier's extracted target (e.g. `"my keys"`), else the transcript.
- Intent `general` → the transcript. Ollama often classifies a bare `"keys"` or
  `"my wallet"` as general. The lookup result is only used if the text names a
  registered item or a label the cameras have seen; otherwise the normal Ollama
  chat reply is kept (e.g. "what's the weather" is unaffected).
- Intents `note` / `alarm` → no lookup.

### 3.3 Is it a registered item? (Postgres)

`find_registered_item()` loads the user's rows from `items` (`owner_id`) and
checks whether the text mentions `item_name` or `object_class` as a whole word
or phrase, with simple singular/plural forms (`key`↔`keys`, `glass`↔`glasses`,
`battery`↔`batteries`). The longest (most specific) name wins, then the newest.
"hockey" does not match "key".

### 3.4 Path 1 — registered item: search by embedding

1. Read `items.embedding` (the item's 512-d CLIP vector, stored at registration).
2. Vector search `zone_cameras_embeddings`, filtered to **all of the user's
   zones** (`zones.user_id`), up to `VOICE_CANDIDATES` (50) hits with cosine
   similarity ≥ `VOICE_MIN_SIMILARITY` (0.7). The threshold stops unrelated crops
   from showing up just because they're recent.
3. Rank (§3.6) and return the top 5.

If an older item has no stored embedding, its `object_class` is searched by
label instead (`mode: "label"`, still `registered: true`).

Spoken reply: *"I last saw your keys in Master Bedroom on camera cam_living
just now, 90% confidence. It was seen in 2 places; they're shown under Objects
Identified."*

### 3.5 Path 2 — not registered: search by label

1. Build label candidates from the text: content words (stop-words like
   "where / is / my / find" removed), adjacent word pairs (YOLO has multi-word
   labels such as `cell phone`), and the whole phrase, each with singular/plural
   forms. `"find the cell phone"` → `cell phone`, `cell phones`, `phone`, `phones`, …
2. Filter `zone_cameras_embeddings` on `label` ∈ candidates and `zone_id` ∈ the
   user's zones, newest first (up to `VOICE_LABEL_POINTS`, 200).
3. Rank (§3.6) and return the top 5.
4. Set `registered: false` and a `notice` asking the user to register it.

Spoken reply: *"cup is not a registered item. The latest camera sighting
labelled cup was in Master Bedroom on camera cam_living just now, 95%
confidence. Please register it for better results."*

If nothing matches: *"I couldn't find wallet. It is not a registered item, and
no camera has seen anything with that label yet. Please register it for better
results."*

### 3.6 Ranking: latest time + confidence

`rank_sightings()` in `zone_camera_store.py`:

- Equal-weight Reciprocal Rank Fusion of two rankings: **recency** (`created_ts`,
  1-second resolution) and **confidence** (`confidence_score`).
  `score = 1/(60 + rank_recency) + 1/(60 + rank_confidence)`; tied values share
  a rank, and confidence breaks ties.
- **One result per (zone, camera)**, so five results are five places where the
  object was seen, not five frames from the same camera.

This is different from the live Objects Identified top 5
(`rrf_top_objects()`), which groups by label and also weighs frequency.

### 3.7 Frontend

- `useAudioWS.js` exposes `voiceResult`: one object per server reply with an
  increasing `seq`. The dashboard used to react to `transcript`/`aiResponse`
  string changes, so asking the same question twice did nothing the second
  time.
- `ZoneInventoryDashboard.jsx`, when a reply carries `lookup`:
  - Objects Identified switches to **"Voice: <item>"** mode with a
    `registered` / `not registered` badge and a **Live feed** button back. Live
    polling pauses meanwhile.
  - Each card shows the thumbnail, confidence, zone name and how long ago it was seen.
  - **Not registered:** an amber notice ("…is not a registered item… Register it
    for better results") and a **Register image** button on each card, so the user
    can register straight from the sighting. The next voice query for it then
    takes the embedding path.
  - **Registered:** the item is highlighted in the Registered Objects grid; no
    Register button.
  - Genie logs the transcript and reads the message aloud, as before.

---

## 4. `lookup` payload

Sent as `lookup` on the `/ws/audio` reply (or `null`), and returned by
`POST /api/v1/items/lookup`:

```jsonc
{
  "query": "my keys",
  "registered": true,
  "item": {"id": "item_f10267a6", "name": "keys", "object_class": "keys"},
  "mode": "embedding",            // "embedding" | "label"
  "found": true,
  "notice": null,                 // text to show when not registered
  "message": "I last saw your keys in Master Bedroom on camera cam_living just now, 90% confidence. …",
  "results": [
    {
      "id": "<zone_cameras_embeddings point id>",
      "detection_id": "<same — used by Register image>",
      "name": "keys", "label": "keys",
      "confidence": 0.9,
      "similarity": 0.93,         // embedding path only
      "zone_id": 1, "zone_name": "Master Bedroom",
      "camera_id": "cam_living",
      "created_at": "2026-12-13T05:30:00+00:00",
      "seen_ago": "just now",
      "rank_score": 0.032787,
      "image": "data:image/jpeg;base64,…"
    }
  ]
}
```

Not-registered results also include `subject` and `labels_tried`.

---

## 5. API

| Endpoint | Change |
|---|---|
| `WS /ws/audio?token=<JWT>` | JWT now verified; reply gains a `lookup` field; `response` is the lookup message when the lookup is used |
| `POST /api/v1/items/lookup` `{"text": "where are my keys"}` | **New.** Same lookup over REST, for typed search and testing without a microphone |

---

## 6. Code changes

| File | Change |
|---|---|
| `backend/app/engines/ml/voice_lookup.py` | **New.** Registered-item detection, label candidates, both lookup paths, spoken messages |
| `backend/app/engines/ml/zone_camera_store.py` | Added `search_similar()` (vector search across zones), `recent_by_labels()` (label filter, newest first), `rank_sightings()` |
| `backend/app/api/audio_routes.py` | JWT verification; runs the lookup in a worker thread for `locate`/`general`; adds `lookup` to the reply |
| `backend/app/core/security.py` | `decode_token_optional()` for WebSocket auth |
| `backend/app/api/vision_routes.py` | Uses `decode_token_optional()` (no behaviour change) |
| `backend/app/api/zone_routes.py` | `POST /items/lookup` |
| `frontend/src/hooks/useAudioWS.js` | `voiceResult` per-reply event |
| `frontend/src/pages/ZoneInventoryDashboard.jsx` | Voice mode in Objects Identified, not-registered notice, register from voice results |

No database or Qdrant schema changes. The lookup reuses the stored vectors, so
it never runs CLIP.

---

## 7. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VOICE_TOP_K` | `5` | Results shown under Objects Identified |
| `VOICE_MIN_SIMILARITY` | `0.7` | Minimum cosine similarity for a crop to count as the registered item |
| `VOICE_CANDIDATES` | `50` | Vector-search candidates before ranking |
| `VOICE_LABEL_POINTS` | `200` | Recent label matches considered before ranking |

---

## 8. Verification done

End-to-end test with an in-memory Qdrant, a stand-in for the CLIP model,
SQLite, FastAPI `TestClient`, and stubbed Whisper/Ollama, driving the real
`/ws/audio` loop:

- **Registered** "where are my keys": embedding path. It returns the newest and
  clearest sighting per camera (bedroom, then kitchen), skips the dissimilar
  "cup" crops and another user's zone, and the spoken reply names the place.
  "did I leave my key somewhere" (singular) also matches.
- **Not registered** "where is my cup": label path, newest/clearest first,
  notice set. "find my cups" (plural) gives the same results. "where is my
  wallet" (never seen) gives an empty result with the not-found message.
- **Register from a voice result**, then ask again: switches to the embedding path.
- **WS:** a `locate` reply carries the lookup; a bare "keys" classified as
  `general` still uses it; "what's the weather" keeps the Ollama reply with no
  lookup; `alarm` skips the lookup; invalid or `null` tokens are rejected with 1008.
- The previous Qdrant integration test still passes; `vite build` succeeds.

**Not yet done:** a run with real audio, Whisper and the CLIP model in Docker.

---

## 9. Open items / for discussion

1. **0.7 similarity threshold** was chosen for CLIP ViT-B-32 image-to-image
   matches and needs tuning on real camera crops (`VOICE_MIN_SIMILARITY`).
2. **Search covers all of the user's zones**, not only the zone selected in the
   dropdown, since "where are my keys" is a cross-zone question. Each card shows
   its zone. It could be limited to the selected zone if preferred.
3. **Label path only finds YOLO class names.** "wallet" is only found with the
   fine-tuned model (the base COCO model has no wallet class). A CLIP text→image
   fallback ("black wallet" → similar crops) would cover descriptive queries.
4. **Whisper mis-hearings** ("keys" → "keyes") fall through to "not found".
   Fuzzy matching against registered names and seen labels would help.
5. **Ranking weights** (recency vs confidence) are equal; recency could be
   weighted higher for "where is it now" questions.
