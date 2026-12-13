# Fine-Tuning Backlog

Open follow-ups from the review of the round-2 results (see
`docs/FINE_TUNING_FINDINGS.md`). Nothing here blocks the deployed model; each
item is a way to improve it. Ordered by expected value.

| # | Item | Why | How | Done when |
|---|---|---|---|---|
| 1 | **More data for the five sparse classes**: `hammer` (46 instances), `toolbox` (44), `tape measure` (41), `passport` (18), `game controller` (14) | They have almost no training data, so the model cannot learn them; this is a data problem, not a hyperparameter problem | Roboflow Universe per-class search (Guide Section 3.2: check licence and spot-check 50-100 images), or self-captured and annotated photos; re-split train/val after merging | Each class has at least 50 instances and its per-class mAP50 is reported before and after |
| 2 | **Train longer or with a larger model** | Every run underfits: train and validation loss are still falling and mAP50-95 plateaus around 0.16-0.17 | Try `yolo26s`/`yolo26m` with the same data; consider a longer schedule or higher `patience`; keep the same matched forgetting check so results stay comparable | A larger variant beats 0.165 own-validation mAP50-95 and does not forget more than -14.6% on the kept classes |
| 3 | **Indoor and garage scenes only** | The COCO sample is mostly outdoor and street scenes, but the product targets rooms and garages | Filter COCO images with a scene classifier, or add indoor datasets; compare against the current data with the same evaluation | A run trained on indoor-only data and evaluated on indoor images, with the effect on the kept classes measured |
| 4 | **Golden-set benchmark on real photos** | All results so far are on COCO and LVIS validation images, not on photos from the product's cameras | Capture and annotate 300-400 images (Guide Section 7.2), then run `finetuning/evaluate.py` | `results.json` for base YOLO, YOLOE and the fine-tuned model on the same photos |
| 5 | **Class-stratified COCO sampling** | `--coco-sample-size` draws uniformly, so rare kept classes (`scissors`, `toothbrush`) stay under-represented | Sample COCO images per class instead of uniformly (RUN_LOG finding 10) | Kept-class forgetting for the rarest classes improves at the same sample size |
| 6 | **Unused weights file** | `backend/yolov8n.pt` (6.5 MB) is tracked but nothing references it | Confirm with its author, then remove | File deleted or its use documented |
