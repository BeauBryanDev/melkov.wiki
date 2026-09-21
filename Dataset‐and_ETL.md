# Dataset and ETL

Every model in Melkov - the VLM and the CNN alike - was trained on the same
curated subset of one source dataset:
[[Trever896/openbrush-75k](https://huggingface.co/datasets/Trever896/openbrush-75k)](https://huggingface.co/datasets/Trever896/openbrush-75k),
75,313 public-domain paintings with structured, AI-generated captions. This
page covers why the full dataset was never used as-is, how the subset was
built, and the resizing decision that later gets applied differently by the
VLM and the CNN.

## Why not the full 75,313 images

The complete dataset is 254 GB. That does not fit Google Drive comfortably,
and it does not fit Colab's local disk at all (roughly 100 GB of usable
space once the OS and ML libraries are accounted for). Streaming the full
dataset directly into a training loop was also ruled out: a first metadata-only
audit pass (reading `style`, `genre`, `tags`, and image dimensions without
decoding pixel data) still took over two hours at roughly 9-10 rows/second,
confirming that network I/O to the Hub, not local compute, dominates the
cost of touching every row.

The decision: build a much smaller, stratified subset locally, once, and
never touch the full 254 GB again after that.

## Reservoir sampling: an unbiased subset without downloading everything

The dataset arrives as a stream, in an order that cannot be trusted to be
random, and its true size per style was not known in advance - a plain
"take the first N per style" would silently bias the subset toward whatever
order the source parquet files happen to store. Reservoir sampling solves
this in one pass, with no need to know the total count ahead of time.

For a style bucket with capacity $k$, when the $i$-th eligible item for that
style arrives ($i > k$), it replaces a uniformly random existing slot with
probability:

$$
P(\text{replace slot } j) = \frac{k}{i}, \quad j \sim \text{Uniform}(1, i)
$$

Each item seen so far ends up with equal probability $k/n$ of surviving into
the final reservoir of size $k$, regardless of stream order. Just as
important for cost: an image is only decoded and resized once it is actually
selected for a reservoir slot (insertion or replacement) - rows that are
provisionally rejected by the random draw are never decoded at all, which
keeps CPU cost well below decoding all 75,313 images at full resolution.

## Style caps

Styles were capped asymmetrically, based on real availability discovered
during the metadata audit rather than assumed:

| Style bucket | Cap | Why |
|---|---|---|
| 20 majority styles (Impressionism, Realism, Baroque, ...) | 1,000 each | Balanced representation across dominant styles |
| Fauvism | 870 | All available - below the 1,000 cap |
| Pointillism | 505 | All available |
| Contemporary | 471 | All available |
| New | 314 | All available |
| Action | 98 | All available - too small to cap further |

Two style-level decisions were made before capping: `Synthetic` (Synthetic
Cubism, 119 images) was merged into the `Cubism` bucket rather than kept as
its own class, and `Analytical` (Analytical Cubism, only 23 images
dataset-wide) was excluded entirely - insufficient volume to be a usable
class either way. The result: **22,258 images** across 25 style buckets,
roughly 3-5 GB instead of 254 GB.

## The truncated-label problem

The source dataset's `style` field turned out to store only the first word
of several compound style names - `Post` for Post-Impressionism, `Northern`
for Northern Renaissance, `Color` for Color Field Painting, and so on. Cross-
referencing the `genre` field (which sometimes retained the truncated
remainder as a leftover word, e.g. genre entries like `"Impressionism
landscape"` for style `Post`) confirmed several of these with real evidence.
One bucket - `Art` - resolved to a genuine mix (roughly 75% Art Nouveau,
25% Primitivism) rather than one clean answer; two others (`New`, `Abstract`)
were never resolved with any confidence and were deliberately left
unexpanded rather than guessed. The full resolution table, including which
entries carry which confidence level, lives in the gallery's
`display_style` column, built in a separate migration after the CNN's own
class list surfaced the same truncation problem a second time. Guessing a
plausible-sounding expansion for `New` or `Abstract` would have fabricated a
claim with no evidence behind it, so both were left as-is.

## Resizing: aspect ratio preserved, no letterbox at the ETL stage

Images are downsampled so the longer side is at most 896 pixels, **preserving
their original aspect ratio** - a landscape painting might end up 896x512, a
portrait 640x896. No padding, no forced square canvas, and no stretching.
Every source image in the dataset is already larger than 896px on its longer
side, so this step is pure downsampling, never upscaling.

This matters because the ETL output is shared by two very different
consumers with opposite requirements. The VLM
(Qwen2.5-VL) processes each image at its own native aspect ratio -
padding it to a square would inject meaningless black-pixel tokens the
architecture was never designed to receive. The CNN
(EfficientNetV2-S), by contrast, needs every image in a training batch to
share identical tensor dimensions, so it applies its *own* separate
letterbox-padding step, downstream, inside its own training pipeline - not
here, and not shared with the VLM's data path. The ETL itself stays neutral:
aspect-ratio-preserved JPEGs at quality 90, letting each downstream model
apply whatever shape constraint it actually needs.

## A modular, audited pipeline

The ETL was written as eight separate modules (`config.py`, `image_utils.py`,
`caption_utils.py`, `sampling.py`, `manifest.py`, `statistics.py`,
`compression.py`, `etl.py`) rather than one script, specifically so each
piece could be audited independently before a multi-hour run was committed
to. That audit caught seven real issues before they could waste GPU-adjacent
wall-clock time:

- A dead code path (`SamplingCounters.images_in_reservoir` always returned 0
  - never called, but a landmine for anyone who later trusted it)
- Duplicated reservoir-insertion logic that existed in two places at once,
  risking future edits fixing only one of them
- A filename typo (`compresion.py` vs. the `compression.py` every other
  module imported)
- Inconsistent import paths (`from ETL.config import ...` mixed with
  `from config import ...`) that would have broken as soon as the modules
  were merged into a single deployable script
- A `from __future__ import annotations` that only the first source module
  carried, which is invalid anywhere but the very first line of a merged file
- A manifest field (image width/height) that silently went stale after the
  padding-removal fix above, still reporting the old fixed square size
  instead of each image's real post-resize dimensions

None of these were caught by any test failing loudly - each would have
produced plausible-looking, silently wrong output. Catching them before the
full run, rather than after, is the entire reason the pipeline was split
into reviewable modules in the first place.

## Streaming the full run

The full 75,313-row pass ran under `nohup`, detached from the notebook
kernel, specifically so a dropped browser connection or a Colab kernel
reconnect - both of which happened during the run - would not kill the
underlying process. Two smaller lessons from that run: authenticating to the
Hub with a real token roughly doubled throughput over anonymous requests
(rate-limited), and `tqdm` progress only appears in a `!python script.py`
subprocess cell when stdout is run unbuffered (`python -u`) - without it, the
process is working normally but looks silent for the entire run.

Final wall-clock for the complete pass: **just under 5 hours**, producing
22,258 images and a `manifest.jsonl` with captions, style labels, artist,
dimensions, and a SHA-256 per image.

## Stratified train/val/test split

The final split (86% / 12% / 2%) was computed **per style bucket**, not
globally at random - guaranteeing every style, including the smallest
(Action, 98 images), has at least minimal representation in validation and
test rather than risking a style landing entirely in one split by chance.

| Split | Images |
|---|---|
| Train | 19,142 |
| Validation | 2,672 |
| Test | 444 |
| **Total** | **22,258** |

This same split, and the same manifest, is reused unchanged for the CNN
classifier - no second ETL pass was needed, only a relabeling step mapping
the 25 ETL style buckets down to the CNN's 15 target classes.