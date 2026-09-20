<html><head></head><body><h1>VLM Fine-Tuning</h1>
<p>Melkov's vision-language capability - <code>vlm_describe</code> - is a QLoRA fine-tune of
Qwen2.5-VL-7B-Instruct, trained on a curated, style-balanced subset of the
OpenBrush art dataset. This page
covers the math behind the fine-tuning method, the hardware and hyperparameter
decisions, and the engineering problems encountered along the way.</p>
<h2>Why QLoRA</h2>
<p>Full fine-tuning of a 7-billion-parameter model means updating every weight
and storing an optimizer state (two moment tensors per parameter for AdamW) at
full precision - well beyond what a single GPU session can hold comfortably
alongside activations for a vision-language model, where each image becomes
hundreds to over a thousand visual tokens. QLoRA solves this with two
independent ideas combined: the frozen base model is quantized to 4 bits to
shrink its memory footprint, and only a small pair of low-rank adapter
matrices - injected alongside the frozen weights - are trained at higher
precision. The frozen base never receives a gradient.</p>
<h2>Quantization: NF4</h2>
<p>The base model's weights are stored in <strong>NF4</strong> (4-bit NormalFloat), a
quantization scheme designed around the fact that pretrained weights are
approximately normally distributed. Rather than spacing quantization levels
uniformly (as INT4 would), NF4 places them at the quantiles of a standard
normal distribution, so more representational precision falls where weight
values actually cluster - near zero - and less is wasted on the distribution's
sparse tails.</p>
<p>For a weight block $W$, quantization computes:</p>
<p>$$
W_{NF4} = \text{round}\left(\frac{W}{c}\right), \quad c = \frac{\max(|W|)}{\text{absmax of the NF4 grid}}
$$</p>
<p>where $c$ is a per-block scaling constant (block-wise quantization keeps blocks
small enough that a single outlier doesn't blow out the scale for an entire
tensor). At inference and during the forward pass, blocks are dequantized back
to a compute dtype (bfloat16) on the fly - the 4-bit representation only ever
exists at rest, in memory.</p>
<h2>Low-Rank Adaptation (LoRA)</h2>
<p>Instead of updating a weight matrix $W_0 \in \mathbb{R}^{d \times k}$ directly,
LoRA freezes $W_0$ entirely and learns an additive update constrained to low
rank:</p>
<p>$$
W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r} BA
$$</p>
<p>where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and
$r \ll \min(d, k)$. $A$ is initialized from a random Gaussian and $B$ is
initialized to zero, so $\Delta W = 0$ at the start of training - the
fine-tuned model is identical to the base model before the first gradient
step. $\alpha$ is a scaling factor that controls how strongly the low-rank
update contributes relative to its rank $r$.</p>
<p>Only $A$ and $B$ receive gradients. For Melkov, $r = 32$ and $\alpha = 32$
were applied to the LLM's attention and MLP projections, with the vision
encoder itself kept entirely frozen - the visual features Qwen2.5-VL already
learned during its own pretraining transfer well to paintings without needing
adaptation; only the language side needs to learn art-specific description
patterns and vocabulary.</p>
<p>This configuration trained <strong>80,740,352 of 8,372,907,008 parameters - 0.96%
of the model</strong>.</p>
<h2>QLoRA: combining both</h2>
<p>QLoRA runs both ideas in the same forward pass: $W_0$ stays quantized in NF4
and is dequantized block-by-block only as needed to compute activations,
while $A$ and $B$ stay in full precision and accumulate gradients normally.
The backward pass only needs gradients with respect to $A$ and $B$ - the
frozen base contributes no optimizer state at all, which is most of what
makes this fit in a fraction of the memory full fine-tuning would need.</p>
<h2>The training objective</h2>
<p>The model is trained with standard next-token cross-entropy, computed only
over the caption tokens, conditioned on the image tokens and instruction that
precede them in the sequence:</p>
<p>$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta\left(y_t \mid y_{&lt;t}, , x_{\text{image}}, , x_{\text{instruction}}\right)
$$</p>
<p>where $x_{\text{image}}$ is the sequence of visual tokens produced by the
vision encoder and projector, and $y_{1..T}$ is the target caption. Loss
on the image and instruction tokens themselves is masked out - the model is
never penalized for not "predicting" the input.</p>
<h2>Data pipeline decisions</h2>
<p>Two decisions in how images reached the model mattered enough to call out
explicitly:</p>
<ul>
<li><strong>Lazy loading.</strong> With close to 19,000 training images, materializing every
image into memory upfront is not viable. Images are opened from disk only
when a batch actually needs them, via a <code>Dataset.with_transform()</code> applied
at access time rather than at dataset-construction time.</li>
<li><strong>No forced square resolution.</strong> Qwen2.5-VL uses native dynamic
resolution - each image is tokenized at its own aspect ratio, not resized to
a fixed square. An earlier version of the preprocessing pipeline padded
images to a square canvas with black borders (a pattern that is correct for
CNN training, where batching requires uniform tensor shapes  before this was caught and
corrected: padding a VLM's input this way injects meaningless black-pixel
tokens and fights the architecture's own design. Images are instead
downsampled preserving aspect ratio, matching what the processor expects.</li>
</ul>
<h2>Hardware and the benchmark-first approach</h2>
<p>Training ran on an NVIDIA RTX PRO 6000 Blackwell (95 GB VRAM) in a Colab
notebook. Rather than guessing a batch size, a short benchmark (30 steps, no
checkpointing, no evaluation) was run across several <code>(per_device_batch_size, gradient_accumulation_steps)</code> configurations, all holding the effective batch
size at 16:</p>

per-device batch | grad accum | throughput | peak VRAM
-- | -- | -- | --
1 | 16 | 3.72 img/s | 7.56 GB
2 | 8 | 4.42 img/s | 9.26 GB
4 | 4 | 4.78 img/s (peak) | 11.65 GB
8 | 2 | 4.67 img/s | 14.28 GB
16 | 1 | 4.34 img/s | 16.16 GB
32 | 1 | 4.43 img/s (effective batch 32) | 22.28 GB


<p>Held-out test set (667 images never seen during training or evaluation):
<strong>test loss 0.9027</strong>, corresponding to a perplexity of roughly $e^{0.9} \approx 2.46$</p>
<ul>
<li>on average, the model's uncertainty over the next token is comparable to
choosing between about two and a half equally likely options, a reasonable
result for open-ended descriptive generation rather than a memorization task.
<code>load_best_model_at_end</code> retained the checkpoint from step 3000 (best eval
loss), not the final step, as a safeguard against the mild overfitting visible
in the widening gap between train and eval loss in the later epochs.</li>
</ul>
<h2>Engineering problems encountered</h2>
<p>None of these were modeling problems - all were fixed without retraining:</p>
<ul>
<li><strong><code>torchao</code> version mismatch.</strong> The pinned <code>peft</code> version required a newer
<code>torchao</code> than the environment shipped with, raising an <code>ImportError</code> before
merging could even begin. Fixed with a version upgrade.</li>
<li><strong>Import order bug (<code>&lt;EOS_TOKEN&gt;</code> not found).</strong> <code>SFTTrainer</code> raised a
vocabulary error because the tokenizer's EOS token had been replaced with an
unresolved placeholder. The root cause was import order: Unsloth patches
<code>trl</code>'s tokenizer handling, but only if <code>import unsloth</code> happens before any
<code>trl</code>/<code>transformers</code> import. Reordering the imports fixed it.</li>
<li><strong>JPEG <code>draft()</code> mode ordering.</strong> An attempt to speed up ETL image decoding
with PIL's <code>draft()</code> (which lets JPEG decode directly at a reduced scale)
produced only a marginal speedup at first, because <code>ImageOps.exif_transpose()</code>
was called before <code>draft()</code>, forcing a full decode to apply the EXIF
rotation before the draft optimization could apply to anything. Reordering
so <code>draft()</code> runs first, while the image is still lazy, fixed it.</li>
<li><strong>ONNX opset and external-data surprises.</strong> These affected the CNN export,
not the VLM - covered in  a CNN Art Style Classifier</a>.</li>
</ul>
<h2>Cost</h2>
<p>Benchmark: ~8 credits. Full 3-epoch training run: ~32 credits. Total: <strong>40
credits</strong> on Blackwell at 9 credits/hour, for a wall-clock time in the range
the benchmark projected before a single full epoch was committed to.</p></body></html># VLM Fine-Tuning

Melkov's vision-language capability - `vlm_describe` - is a QLoRA fine-tune of
Qwen2.5-VL-7B-Instruct, trained on a curated, style-balanced subset of the
OpenBrush art dataset  : Trever896/openbrush-75k .

## Why QLoRA

Full fine-tuning of a 7-billion-parameter model means updating every weight
and storing an optimizer state (two moment tensors per parameter for AdamW) at
full precision - well beyond what a single GPU session can hold comfortably
alongside activations for a vision-language model, where each image becomes
hundreds to over a thousand visual tokens. QLoRA solves this with two
independent ideas combined: the frozen base model is quantized to 4 bits to
shrink its memory footprint, and only a small pair of low-rank adapter
matrices - injected alongside the frozen weights - are trained at higher
precision. The frozen base never receives a gradient.

## Quantization: NF4

The base model's weights are stored in **NF4** (4-bit NormalFloat), a
quantization scheme designed around the fact that pretrained weights are
approximately normally distributed. Rather than spacing quantization levels
uniformly (as INT4 would), NF4 places them at the quantiles of a standard
normal distribution, so more representational precision falls where weight
values actually cluster - near zero - and less is wasted on the distribution's
sparse tails.

For a weight block $W$, quantization computes:

$$
W_{NF4} = \text{round}\left(\frac{W}{c}\right), \quad c = \frac{\max(|W|)}{\text{absmax of the NF4 grid}}
$$

where $c$ is a per-block scaling constant (block-wise quantization keeps blocks
small enough that a single outlier doesn't blow out the scale for an entire
tensor). At inference and during the forward pass, blocks are dequantized back
to a compute dtype (bfloat16) on the fly - the 4-bit representation only ever
exists at rest, in memory.

## Low-Rank Adaptation (LoRA)

Instead of updating a weight matrix $W_0 \in \mathbb{R}^{d \times k}$ directly,
LoRA freezes $W_0$ entirely and learns an additive update constrained to low
rank:

$$
W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r} BA
$$

where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and
$r \ll \min(d, k)$. $A$ is initialized from a random Gaussian and $B$ is
initialized to zero, so $\Delta W = 0$ at the start of training - the
fine-tuned model is identical to the base model before the first gradient
step. $\alpha$ is a scaling factor that controls how strongly the low-rank
update contributes relative to its rank $r$.

Only $A$ and $B$ receive gradients. For Melkov, $r = 32$ and $\alpha = 32$
were applied to the LLM's attention and MLP projections, with the vision
encoder itself kept entirely frozen - the visual features Qwen2.5-VL already
learned during its own pretraining transfer well to paintings without needing
adaptation; only the language side needs to learn art-specific description
patterns and vocabulary.

This configuration trained **80,740,352 of 8,372,907,008 parameters - 0.96%
of the model**.

## QLoRA: combining both

QLoRA runs both ideas in the same forward pass: $W_0$ stays quantized in NF4
and is dequantized block-by-block only as needed to compute activations,
while $A$ and $B$ stay in full precision and accumulate gradients normally.
The backward pass only needs gradients with respect to $A$ and $B$ - the
frozen base contributes no optimizer state at all, which is most of what
makes this fit in a fraction of the memory full fine-tuning would need.

## The training objective

The model is trained with standard next-token cross-entropy, computed only
over the caption tokens, conditioned on the image tokens and instruction that
precede them in the sequence:

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta\left(y_t \mid y_{<t}, \, x_{\text{image}}, \, x_{\text{instruction}}\right)
$$

where $x_{\text{image}}$ is the sequence of visual tokens produced by the
vision encoder and projector, and $y_{1..T}$ is the target caption. Loss
on the image and instruction tokens themselves is masked out - the model is
never penalized for not "predicting" the input.

## Data pipeline decisions

Two decisions in how images reached the model mattered enough to call out
explicitly:

- **Lazy loading.** With close to 19,000 training images, materializing every
  image into memory upfront is not viable. Images are opened from disk only
  when a batch actually needs them, via a `Dataset.with_transform()` applied
  at access time rather than at dataset-construction time.
- **No forced square resolution.** Qwen2.5-VL uses native dynamic
  resolution - each image is tokenized at its own aspect ratio, not resized to
  a fixed square. An earlier version of the preprocessing pipeline padded
  images to a square canvas with black borders (a pattern that is correct for
  CNN training, where batching requires uniform tensor shapes before this was caught and
  corrected: padding a VLM's input this way injects meaningless black-pixel
  tokens and fights the architecture's own design. Images are instead
  downsampled preserving aspect ratio, matching what the processor expects.

## Hardware and the benchmark-first approach

Training ran on an NVIDIA RTX PRO 6000 Blackwell (95 GB VRAM) in a Colab
notebook. Rather than guessing a batch size, a short benchmark (30 steps, no
checkpointing, no evaluation) was run across several `(per_device_batch_size,
gradient_accumulation_steps)` configurations, all holding the effective batch
size at 16:

| per-device batch | grad accum | throughput | peak VRAM |
|---|---|---|---|
| 1 | 16 | 3.72 img/s | 7.56 GB |
| 2 | 8 | 4.42 img/s | 9.26 GB |
| **4** | **4** | **4.78 img/s (peak)** | **11.65 GB** |
| 8 | 2 | 4.67 img/s | 14.28 GB |
| 16 | 1 | 4.34 img/s | 16.16 GB |
| 32 | 1 | 4.43 img/s (effective batch 32) | 22.28 GB |

Throughput does not increase monotonically with batch size or VRAM used - it
peaks at batch 4 and *declines* past it. Beyond a certain point, per-sample
memory pressure pushes the framework into more aggressive gradient offloading
between host and device, which costs more in transfer overhead than it saves
in occupancy. Filling the GPU is not the same goal as training fast; the
configuration actually used was the one with the highest measured throughput,
not the one with the highest VRAM utilization.

## Final configuration

| Hyperparameter | Value |
|---|---|
| Base model | Qwen2.5-VL-7B-Instruct (4-bit NF4) |
| LoRA rank $r$ | 32 |
| LoRA alpha $\alpha$ | 32 |
| Target modules | LLM attention + MLP projections (vision encoder frozen) |
| Per-device batch size | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Epochs | 3 |
| Learning rate | 2e-4, with warmup |
| Optimizer | AdamW (8-bit) |
| Precision | bfloat16 compute, NF4 storage |

## Training results

| Step | Train loss | Eval loss |
|---|---|---|
| 500 | 0.9959 | 0.9733 |
| 1000 | 0.9126 | 0.9296 |
| 1500 | 0.8516 | 0.9115 |
| 2000 | 0.8456 | 0.8936 |
| 2500 | 0.7542 | 0.8950 |
| 3000 | 0.7550 | 0.8878 |
| 3500 (final) | 0.7237 | **0.8822 (best)** |

Held-out test set (667 images never seen during training or evaluation):
**test loss 0.9027**, corresponding to a perplexity of roughly $e^{0.9} \approx 2.46$
- on average, the model's uncertainty over the next token is comparable to
choosing between about two and a half equally likely options, a reasonable
result for open-ended descriptive generation rather than a memorization task.
`load_best_model_at_end` retained the checkpoint from step 3000 (best eval
loss), not the final step, as a safeguard against the mild overfitting visible
in the widening gap between train and eval loss in the later epochs.

## Engineering problems encountered

None of these were modeling problems - all were fixed without retraining:

- **`torchao` version mismatch.** The pinned `peft` version required a newer
  `torchao` than the environment shipped with, raising an `ImportError` before
  merging could even begin. Fixed with a version upgrade.
- **Import order bug (`<EOS_TOKEN>` not found).** `SFTTrainer` raised a
  vocabulary error because the tokenizer's EOS token had been replaced with an
  unresolved placeholder. The root cause was import order: Unsloth patches
  `trl`'s tokenizer handling, but only if `import unsloth` happens before any
  `trl`/`transformers` import. Reordering the imports fixed it.
- **JPEG `draft()` mode ordering.** An attempt to speed up ETL image decoding
  with PIL's `draft()` (which lets JPEG decode directly at a reduced scale)
  produced only a marginal speedup at first, because `ImageOps.exif_transpose()`
  was called before `draft()`, forcing a full decode to apply the EXIF
  rotation before the draft optimization could apply to anything. Reordering
  so `draft()` runs first, while the image is still lazy, fixed it.
- **ONNX opset and external-data surprises.** These affected the CNN export,
  not the VLM .
## Cost

Benchmark: ~8 credits. Full 3-epoch training run: ~32 credits. Total: **40
credits** on Blackwell at 9 credits/hour, for a wall-clock time in the range
the benchmark projected before a single full epoch was committed to.