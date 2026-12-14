# YOLO vs. YOLOE — Which to Use, and How

`app/engines/vision/vision_engine.py` supports three real detection engines,
selected by config, not code: `yolo`, `yoloe`, and `finetuned` (this project's
own fine-tuned checkpoint — see `FINE_TUNING_YOLO_GUIDE.md`). **The app
serves the fine-tuned engine by default and it is the only one the UI
uses; there is no engine toggle.** Base `yolo` and `yoloe` stay fully
implemented as config-only options, selected with `VISION_MODEL_TYPE` at
startup. This guide is the practical "which one, and how" reference for
base YOLO vs. YOLOE specifically — for the research behind *why* YOLOE exists
and its real accuracy numbers, see `FINE_TUNING_YOLO_GUIDE.md` (Section 2);
for the fine-tuned model the app runs, see that same guide's Section 9.

## TL;DR

| | **YOLO** (`VISION_MODEL_TYPE=yolo`) | **YOLOE** (`VISION_MODEL_TYPE=yoloe`) |
|---|---|---|
| Detects | Fixed 80 COCO classes only | All 80 COCO classes **plus** a ~250-item curated home vocabulary (kitchen, living room, bedroom, bathroom, workspace) — ~297 classes by default, or a custom list via `VISION_CUSTOM_CLASSES` |
| Covers `keys`/`wallet`/`sunglasses`? | No — not COCO classes, no version of YOLO fixes this | Yes, by default |
| Accuracy | 40.9 mAP (YOLO26n, on its known 80 classes) | ~30 mAP (YOLOE-S, zero-shot) — a real, meaningful step down |
| Training/dataset work required | None (pretrained) | None (pretrained, zero-shot) |
| Default weights | `yolo26n.pt` | `yoloe-26n-seg.pt` |

**Use YOLO for anything already in COCO's 80 classes** — more accurate, and that's
what it's built for. **Use YOLOE when you need the broader coverage** (`keys`,
`wallet`, `sunglasses`, or general home items YOLO structurally can't detect) —
accept the accuracy tradeoff in exchange for zero fine-tuning/dataset work.

## Switching engines

The UI has no engine toggle: the header shows a static **Fine-tuned YOLO**
label and `CameraFeedDashboard.jsx` always requests `?engine=finetuned` on
the `/ws/vision` WebSocket. The backend's `vision_routes.py` accepts only that
key (a client sending `?engine=yolo` is logged and served the default). To
run base YOLO or YOLOE instead, set `VISION_MODEL_TYPE=yolo` or `yoloe` (see
below) and restart the backend; every detection response carries an `engine`
field alongside `detections`, so you can confirm which engine served it.

## Setting the startup default — env vars

`VISION_MODEL_TYPE` picks the engine the backend serves at boot, and the one
anything outside the running app (scripts, `VisionTracker`, tests) gets. It
defaults to `finetuned`. **`docker-compose.yml`'s `backend`
service already wires all four vars through**:

| Var | Applies to | Default | Purpose |
|---|---|---|---|
| `VISION_MODEL_TYPE` | All | `finetuned` | `finetuned`, `yolo` or `yoloe` — which engine the app serves and `VisionTracker` builds |
| `FINE_TUNED_YOLO_MODEL_PATH` | **`"finetuned"` key only** | unset (defaults to the baked-in `backend/weights/lostfound_yolo26n_best.pt`) | Overrides which checkpoint the `"finetuned"` engine key loads — never affects the `"yolo"` key, which is always base COCO-pretrained regardless of this var, so the two stay independent |
| `YOLO_MODEL_PATH` | Both (legacy) | `yolo26n.pt` (YOLO) / `yoloe-26n-seg.pt` (YOLOE) | Still read by both for back-compat — avoid setting this if you only want to override YOLO's weights, since YOLOE would pick up the same value |
| `VISION_CUSTOM_CLASSES` | YOLOE only | 80 COCO classes + ~250 curated home items (~297 total) | Comma-separated class names passed to `set_classes()` — **replaces** the default entirely, doesn't add to it |

```bash
# .env, then docker compose up -d --no-deps backend (restart only — no rebuild needed,
# these are runtime env vars, not baked into the image)

# Switch to YOLOE, keep default classes
VISION_MODEL_TYPE=yoloe

# Switch to YOLOE with your own class list
VISION_MODEL_TYPE=yoloe
VISION_CUSTOM_CLASSES=keys,wallet,sunglasses

# Back to YOLO (or just remove/comment out VISION_MODEL_TYPE — it's the default)
VISION_MODEL_TYPE=yolo
```

Confirm which engine actually loaded via the backend's logs:
```bash
docker logs -f vision_assist_api
# look for: "YOLOVisionEngine loaded '/opt/weights/yolo26n.pt' (conf>=0.5)."
# or:       "YOLOEVisionEngine loaded '/opt/weights/yoloe-26n-seg.pt' with classes=[...] (conf>=0.5)."
```

`vision_routes.py` also logs which engine class is live the moment a browser
connects to `/ws/vision`, if you'd rather check per-connection than at boot.

## Testing base YOLO vs. YOLOE

Bring the stack up with `VISION_MODEL_TYPE=yolo` set, then test from the
browser:

```bash
docker-compose up -d --build backend postgres frontend
docker logs -f vision_assist_api   # wait for boot
```

**Neither engine has a UI control** and the browser UI always requests
`?engine=finetuned`, so test these two with the direct WebSocket script
(`docs/TESTING_LOCAL_AND_CODESPACES.md`, Option A) and **no `engine`
parameter**, so the backend serves whatever `VISION_MODEL_TYPE` selected.
Each run needs its own boot (`VISION_MODEL_TYPE=yolo`, then
`VISION_MODEL_TYPE=yoloe`, restarting the backend in between):

1. With the engine set to `yolo`, hold up a phone/keys/wallet. `keys`/
   `wallet` should **not** appear as bounding boxes — confirms the class gap.
2. Restart with `VISION_MODEL_TYPE=yoloe` (the engine takes a moment to load).
3. Same objects, same framing. Expect the same everyday classes (`person`,
   `cell phone`) plus, potentially, `keys`/`wallet`/`sunglasses` — at visibly
   lower confidence scores than YOLO reported for the classes both engines
   know. That's the accuracy tradeoff from the TL;DR table, observed
   directly, not just read about.
4. Remove `VISION_MODEL_TYPE` and restart to return to the fine-tuned default.

## Why not just always use YOLOE?

Since YOLOE can detect *everything* YOLO can plus the custom classes, it's
tempting to make it the default. Don't, for two concrete reasons:

1. **Accuracy regresses on the classes that already work.** `phone`/`backpack`
   detection would get measurably worse (YOLO26n's 40.9 mAP vs. YOLOE's ~30 mAP
   zero-shot) for no benefit, since YOLO already handles those classes well.
2. **It's still not a substitute for fine-tuning if the home/garage items it
   covers need to work *reliably*** — YOLOE is the fast, zero-effort option
   to prototype with; a properly fine-tuned model (see
   `FINE_TUNING_YOLO_GUIDE.md` — done and deployed, the app's default
   "Fine-tuned YOLO" engine) is the higher-accuracy path on a curated
   47-class vocabulary, already live, for exactly the cases where YOLOE's
   zero-shot results prove insufficient for real use, not just a demo.
