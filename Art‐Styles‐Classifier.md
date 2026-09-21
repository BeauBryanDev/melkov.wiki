# CNN Style Classifier

Melkov's `art_style_identifier` tool is a transfer-learned EfficientNetV2-S
classifier, exported to ONNX for torch-free inference. Given a painting, it
returns a softmax distribution over 15 art-historical style classes. This page
covers the convolutional and classification math, the two-phase training
strategy, the throughput-driven batch size decision, and a domain shift
problem discovered after deployment that is worth documenting honestly rather
than glossing over.

## The convolution operation

A 2D convolution slides a learned kernel $K$ over an input feature map $I$,
computing a weighted sum at every spatial position:

$$
(I * K)(i, j) = \sum_{m} \sum_{n} I(i+m,\, j+n) \cdot K(m, n)
$$

Stacking many of these layers lets the network build up a hierarchy of
features - edges and textures in early layers, brushwork and compositional
patterns in deeper ones - which is the entire premise of using a
convolutional architecture for painting classification rather than treating
pixels as an unstructured input.

EfficientNetV2 in particular is built from **MBConv** and **Fused-MBConv**
blocks: depthwise separable convolutions (splitting a standard convolution
into a per-channel spatial pass and a 1x1 channel-mixing pass, which cuts
computation sharply relative to a full dense convolution) combined with
squeeze-and-excitation gating that lets the network reweight channels by
their global importance to the current input. The "V2" scaling strategy
balances network depth, width, and input resolution jointly rather than
scaling any one dimension in isolation.

## Transfer learning, not training from scratch

The backbone starts from ImageNet-pretrained weights. Formally, let
$\theta_{\text{backbone}}$ be the convolutional feature extractor's
parameters and $\theta_{\text{head}}$ the final classification layer's
parameters (mapping pooled features to 15 logits). Training proceeded in two
phases:

**Phase 1 - head only.** $\theta_{\text{backbone}}$ is frozen
($\nabla_{\theta_{\text{backbone}}} \mathcal{L} $ is never computed), and only
$\theta_{\text{head}}$ is updated. This lets the new classification head
adapt to art-style categories without disturbing the general visual features
ImageNet already taught the network.

**Phase 2 - full fine-tune.** $\theta_{\text{backbone}}$ is unfrozen and
updated jointly with $\theta_{\text{head}}$, at a lower learning rate, so the
backbone's features specialize toward painting-specific texture and
brushwork cues without catastrophically overwriting what it already knows.

## Classification head: softmax and cross-entropy

The backbone's pooled output feeds a linear layer producing 15 raw logits
$z_1, \ldots, z_{15}$. Softmax converts these into a probability
distribution:

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{15} e^{z_j}}
$$

Training minimizes cross-entropy against the true style label $y$ (as a
one-hot vector over the 15 classes):

$$
\mathcal{L} = -\sum_{c=1}^{15} y_c \log(p_c)
$$

At inference, `art_style_identifier` sorts $p_1, \ldots, p_{15}$ and returns
the top 3 with their probabilities - the shape the frontend's "Style
Analysis" panel renders directly.

## Why the CNN pads to a square  

The VLM deliberately does *not* pad images to a square -
Qwen2.5-VL processes each image at its native aspect ratio. The CNN does the
opposite on purpose: batched training requires every image in a batch to
share the same tensor shape, so each image is letterbox-padded to a square
canvas rather than stretched, preserving proportions while satisfying the
batching constraint. These are not contradictory decisions - they follow from
what each architecture actually requires.

## Benchmark-driven batch size, and why Phase 2 needed a smaller batch

Following the same measure-first discipline used for the VLM, the batch size
was tuned empirically rather than assumed - and the two training phases
turned out to need very different values, for a specific memory-related
reason.

| Config tried | Phase 1 (frozen backbone) | Phase 2 (unfrozen) |
|---|---|---|
| Batch 48 | Worked, ~4.5/40 GB used | Out of memory |
| Batch 32 | - | Out of memory |
| Batch 16 | Worked | Out of memory |
| **Batch 12** | **Worked** | **Worked, ~16/40 GB used** |

The gap is not inconsistency - it is a direct consequence of what
`requires_grad = False` does. With the backbone frozen, PyTorch never builds
an autograd graph for those layers, so no intermediate activations need to be
retained for a backward pass that will never run there - only the small
classification head needs gradient memory. Once the backbone is unfrozen,
every convolutional layer's activations across the entire network must be
retained for backpropagation, and at 896x896 input resolution - well above
the roughly 384-480px range EfficientNetV2 was calibrated against - those
activations are large. The final A100 (40 GB) configuration was batch size
12, using roughly 16 GB in Phase 2.

## Final configuration and results

| Setting | Value |
|---|---|
| Backbone | EfficientNetV2-S, ImageNet-pretrained |
| Classes | 15  
| Input resolution | 896x896, letterbox-padded |
| Phase 1 epochs | 3 (head only) |
| Phase 2 epochs | 15 (full fine-tune) |
| Batch size | 12 |
| Framework | PyTorch, exported to ONNX for inference |

| Phase | Epoch | Train acc | Val acc |
|---|---|---|---|
| 1 | 3/3 | 0.4953 | 0.5247 |
| 2 | 1/15 | 0.5667 | 0.6732 |
| 2 | 3/15 | 0.7782 | 0.7068 |
| 2 | 6/15 | 0.9314 | 0.7263 |

**Held-out test set: 74.4% accuracy, test loss 1.0852.** From epoch 3 of
Phase 2 onward, train loss kept falling toward near-zero while val loss
climbed - a textbook overfitting signature - but val accuracy kept improving
regardless, because the model was growing more *confident* in its correct
predictions faster than it was making new mistakes. The best validation-accuracy
checkpoint was saved after every epoch, mirroring the VLM's
`load_best_model_at_end` safeguard, so the deployed model is the strongest
validation checkpoint reached, not simply the last epoch trained.

## ONNX export: two problems, neither a modeling issue

- **Opset mismatch.** Requesting `opset_version=17` triggered PyTorch's newer
  `torch.export`-based exporter to build the graph at opset 18 internally,
  then fail while trying to convert it down to 17 (a version-converter bug in
  one specific operator's axis handling). The fix was to stop requesting a
  downgrade at all: export directly at opset 18.
- **External data files.** The same exporter, by default, writes large weight
  tensors to a separate `.onnx.data` file alongside a small `.onnx` graph
  file - a valid ONNX format, but easy to mistake for a broken/truncated
  export if only the small file gets copied. Consolidating both into a single
  self-contained file (`onnx.save(..., save_as_external_data=False)`) avoids
  the split entirely.

Both PyTorch and ONNX Runtime outputs were compared afterward across
20 random inputs: identical top-3 rankings on all 20, with a maximum
post-softmax probability difference of about 0.0006 - well within the noise
expected from bfloat16 training precision, and confirmation that the
exported model is safe to serve without PyTorch installed in production.

## A domain shift lesson worth keeping

74.4% test accuracy holds on data drawn from the same distribution as
training - professionally photographed museum reproductions: flat framing,
cropped tight to the canvas, controlled studio lighting. Running the same
model against real phone photos of paintings - including floor, wall, and
shadows around the canvas, taken from an angle - produced confidently wrong
predictions, dominated by texture-heavy classes like Cubism and Abstract
regardless of the painting's actual style.

This is not a training bug. It is **distribution shift**: the classifier
never saw a single training example with visible background context, so
those pixels are simply out-of-distribution input, and the model's
confidence calibration offers no signal that it has left familiar territory.
The vision-language tool (`vlm_describe`) handles the same photos
gracefully, because Qwen2.5-VL's own pretraining already spans a vastly
broader distribution of real-world photography before any art-specific
fine-tuning was ever applied - the CNN, by contrast, is a much smaller
specialist trained on a narrow, single-domain dataset, and inherits exactly
the fragility that trade-off implies outside that domain.