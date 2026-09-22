# Melkov - Aegis Art Atelier

Melkov is an AI art expert agent: a general-purpose orchestrator (Claude
Sonnet 5) coordinating ten specialized tools, including a vision-language
model and a convolutional classifier both fine-tuned from scratch for this
project, museum-collection search across multiple public APIs, image
generation, retrieval-augmented art history, and a self-curated fallback
gallery.

Live: [[melkov.tensorgeek.com](https://melkov.tensorgeek.com/)](https://melkov.tensorgeek.com)

## What Melkov does

Upload a painting, and Melkov describes its subject, style, composition,
lighting, color, and mood - then, if asked, classifies its style with a
confidence breakdown, finds comparable works across the Met, Cleveland
Museum of Art, the Louvre, and the British Museum, discusses art history
with citations, or generates a new piece from a text prompt.

## At a glance

| | |
|---|---|
| Orchestrator | Claude Sonnet 5 |
| Fine-tuned VLM | Qwen2.5-VL-7B-Instruct (QLoRA) |
| Style classifier | EfficientNetV2-S, exported to ONNX |
| Training dataset | 22,258 curated images, OpenBrush-75k subset |
| Tools | 10 |
| External APIs | 6 |

## Documentation

- **[[Architecture](https://github.com/BeauBryanDev/melkov/wiki/Architecture)** - the agent loop, the ten tools, and the
  two core design principles the whole system follows
- **[[VLM Fine-Tuning](https://github.com/BeauBryanDev/melkov/wiki/FINE%E2%80%90TUNING)](VLM-Fine-Tuning)** - QLoRA and NF4 quantization math,
  hardware decisions, and the training results
- **[[CNN Style Classifier](https://github.com/BeauBryanDev/melkov/wiki/Art%E2%80%90Styles%E2%80%90Classifier)](CNN-Style-Classifier)** - the transfer-learning
  approach, softmax classification math, and a domain-shift lesson worth
  reading honestly
- **[[Dataset and ETL](https://github.com/BeauBryanDev/melkov/wiki/Dataset%E2%80%90and_ETL)](Dataset-and-ETL)** - reservoir sampling, the
  style-label resolution problem, and the audit that caught seven bugs
  before a multi-hour run
- **[[Agent Orchestration](https://github.com/BeauBryanDev/melkov/wiki/Agent%E2%80%90Orchestration)](Agent-Orchestration)** - the museum-search
  fallback cascade, and the line between prescribed policy and the
  orchestrator's own judgment
- **[[Deployment](https://github.com/BeauBryanDev/melkov/wiki/Deployment)](Deployment)** - the production infrastructure, and why the
  VLM runs nowhere near the backend's own GPU-free VPS
- **[[Tech Stack](https://github.com/BeauBryanDev/melkov/wiki/Tech%E2%80%90Stack)](Tech-Stack)** - the full technology list and every
  external API Melkov calls

## Part of the Aegis portfolio

Melkov is one project among a broader portfolio of specialized AI agents
built under the Aegis name, each pair computer vision with a
domain-specific orchestrated agent.
