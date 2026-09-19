<html><head></head><body><h1>Architecture</h1>
<p>Melkov is an orchestrated agent, not a single monolithic model. A general-purpose
LLM (Claude Sonnet 5) reasons over the conversation and decides, turn by turn,
which specialized tool - if any - can best answer the user. Each tool is a
narrow, verifiable capability: a fine-tuned vision model, a classifier, an image
generator, a museum API client, or a local database lookup. The orchestrator
never fabricates domain-specific claims itself; it delegates them to a tool and
reports back what the tool actually returned.</p>
<p>This page describes the system's structure. Deep dives into the math behind
individual pieces live in their own pages: <a href="https://claude.ai/chat/VLM-Fine-Tuning">VLM Fine-Tuning</a>,
<a href="https://claude.ai/chat/CNN-Style-Classifier">CNN Style Classifier</a>, <a href="https://claude.ai/chat/Dataset-and-ETL">Dataset and ETL</a>,
and <a href="https://claude.ai/chat/Deployment">Deployment</a>.</p>
<h2>System overview</h2>
<pre><code>                              +-------------------+
                              |     Browser       |
                              |  (React frontend) |
                              +---------+---------+
                                        |
                                        | HTTPS
                                        v
                              +-------------------+
                              |   FastAPI backend  |
                              |   (AWS EC2, VPS)   |
                              +---------+---------+
                                        |
                                        v
                              +-------------------+
                              |    Orchestrator    |
                              |  (Claude Sonnet 5)  |
                              +---------+---------+
                                        |
                        tool-calling loop (see below)
                                        |
                                        v
                              +-------------------+
                              |   Response to user  |
                              +-------------------+
</code></pre>
<h2>The agent loop</h2>
<p>Every user message goes through the same loop. The orchestrator is not a fixed
router with if/else rules - it reasons about the message and the conversation
so far, and decides which tool or tools (zero, one, or several) are relevant.</p>
<pre><code> 1. User sends a message (text, and optionally an uploaded image)
              |
              v
 2. Orchestrator (Claude Sonnet 5) reads the message + conversation history
              |
              v
 3. Does answering this require a tool?
              |
      +-------+-------+
      |               |
     NO              YES
      |               |
      v               v
 4a. Answer      4b. Orchestrator selects one or more tools
     directly         and calls them (see tool list below)
      |               |
      |               v
      |          5. Tool executes and returns a structured result
      |               |
      |               v
      |          6. Orchestrator reads the tool result(s)
      |               |
      |               v
      |          7. Does the result suggest another tool call is useful?
      |               |
      |        +------+------+
      |        |             |
      |       YES           NO
      |        |             |
      |        v             |
      |   (loop back to 4b)  |
      |                      v
      +-------------&gt;  8. Orchestrator synthesizes everything
                           into one response, in Melkov's voice
                            |
                            v
                       9. Response returned to the frontend
</code></pre>
<p>Step 7 is what makes this a real loop rather than a single dispatch: the
orchestrator can call more than one tool in the same turn when it judges that
useful. For example, asking Melkov to find artwork of the Roman emperor
Claudius has led it to independently query both the Met and Cleveland museum
tools in the same turn, without either tool call being hardcoded - the
orchestrator decided a second source was worth checking.</p>
<h2>The ten tools</h2>
<pre><code>                         +----------------------------+
                         |   Orchestrator (Claude)    |
                         +--------------+-------------+
                                        |
        +-------------+-------------+--+--+-------------+-------------+
        |             |             |     |             |             |
        v             v             v     v             v             v
+---------------+ +----------+ +--------+ +--------+ +--------+ +----------+
|  vlm_describe | |   art_   | |  flux_ | |  met_  | | louvre_| | british_ |
|  (Qwen2.5-VL  | |  style_  | | generate| | search | | search | | museum_  |
|   fine-tuned) | | identifier| | (image | |        | |        | |  search  |
|               | |  (CNN,   | |  gen)  | |        | |        | |          |
|               | |  ONNX)   | |        | |        | |        | |          |
+---------------+ +----------+ +--------+ +--------+ +--------+ +----------+

        +-------------+             +----------------+     +---------------+
        |             |             |                |     |               |
        v             v             v                v     v               v
  +----------+  +-----------+ +-----------+   +--------------+  +----------------+
  | cleveland_|  |  local_   | |  art_rag  |   |    (future:  |  | artist_advisor |
  |  search   |  | gallery_  | | (art      |   |  rijksmuseum |  | (technique &amp;   |
  |           |  |  search   | | history)  |   |   search,    |  |  artist tips)  |
  |           |  | (own S3   | |           |   |   art_       |  |                |
  |           |  |  + SQLite)| |           |   | institute_   |  |                |
  +----------+  +-----------+ +-----------+   |   chicago)    |  +----------------+
                                                +--------------+
</code></pre>

Tool | What it does | Backed by
-- | -- | --
vlm_describe | Describes an uploaded painting: subject, style, composition, lighting, color, mood | Qwen2.5-VL-7B, QLoRA fine-tuned on a curated art dataset
art_style_identifier | Classifies a painting into one of 15 style labels with a top-3 confidence breakdown | EfficientNetV2-S CNN, exported to ONNX
flux_generate | Generates a new image from a refined text prompt | FLUX
art_rag | Answers art-history questions with citations from a curated book corpus | Retrieval-augmented generation
met_search | Searches the Metropolitan Museum of Art's public collection | Met public REST API
louvre_search | Searches Louvre-attributed artworks | Wikidata SPARQL (the Louvre has no public search API)
british_museum_search | Searches British Museum-attributed artworks | Wikidata SPARQL (the museum's own SPARQL endpoint is discontinued)
cleveland_search | Searches the Cleveland Museum of Art's public collection | Cleveland Museum of Art REST API
local_gallery_search | Falls back to Melkov's own curated gallery when external museum search is weak | SQLite catalog + S3-hosted images, built from the same dataset the VLM and CNN were trained on
artist_advisor | Gives technique and artistic advice | Curated video sources


<h2>Design principle: evidence over invention</h2>
<p>Every tool returns a structured result, never free text the orchestrator has to
guess the shape of. The museum-search tools (<code>met_search</code>, <code>louvre_search</code>,
<code>british_museum_search</code>, <code>cleveland_search</code>) all share the same output contract</p>
<ul>
<li>title, artist, date, image URL, object URL, source museum - so the
orchestrator never needs museum-specific logic to use them. On failure
(timeout, malformed response, no matches), a tool returns an empty result list
with an explicit error field. It never fabricates a plausible-looking result to
fill the gap. This same principle governs <code>art_style_identifier</code>: its
confidence numbers come from an actual softmax over a real forward pass, not
from the orchestrator inferring a number that sounds right.</li>
</ul>
<h2>Design principle: two models, two jobs</h2>
<p>Melkov is built on two separate LLMs with deliberately different roles:</p>
<ul>
<li><strong>Claude Sonnet 5</strong> is the orchestrator: it holds the conversation, decides
which tools to call, and writes every user-facing sentence, in Melkov's
voice.</li>
<li><strong>Qwen2.5-VL-7B</strong> (fine-tuned) is a narrow specialist: given an image, it
returns a structured art description. It is never exposed to the user
directly, and it never carries the conversation.</li>
</ul>
<p>This split was not the original plan - it came from observing the fine-tuned
Qwen model hallucinate a confident art description in response to a text-only
question with no image attached. Three epochs of QLoRA fine-tuning on
image-to-description pairs had taught it to always produce that pattern, image
or not. Rather than fight that bias with prompt engineering, the fix was
architectural: keep Qwen strictly as an image-in, structured-description-out
tool, and let a general-purpose model handle everything conversational,
including deciding when Qwen's tool is even relevant.</p></body></html># Architecture

Melkov is an orchestrated agent, not a single monolithic model. A general-purpose
LLM (Claude Sonnet 5) reasons over the conversation and decides, turn by turn,
which specialized tool - if any - can best answer the user. Each tool is a
narrow, verifiable capability: a fine-tuned vision model, a classifier, an image
generator, a museum API client, or a local database lookup. The orchestrator
never fabricates domain-specific claims itself; it delegates them to a tool and
reports back what the tool actually returned.

This page describes the system's structure. Deep dives into the math behind
individual pieces live in their own pages: [[VLM Fine-Tuning](https://claude.ai/chat/VLM-Fine-Tuning)](VLM-Fine-Tuning),
[[CNN Style Classifier](https://claude.ai/chat/CNN-Style-Classifier)](CNN-Style-Classifier), [[Dataset and ETL](https://claude.ai/chat/Dataset-and-ETL)](Dataset-and-ETL),
and [[Deployment](https://claude.ai/chat/Deployment)](Deployment).

## System overview

```
                              +-------------------+
                              |     Browser       |
                              |  (React frontend) |
                              +---------+---------+
                                        |
                                        | HTTPS
                                        v
                              +-------------------+
                              |   FastAPI backend  |
                              |   (AWS EC2, VPS)   |
                              +---------+---------+
                                        |
                                        v
                              +-------------------+
                              |    Orchestrator    |
                              |  (Claude Sonnet 5)  |
                              +---------+---------+
                                        |
                        tool-calling loop (see below)
                                        |
                                        v
                              +-------------------+
                              |   Response to user  |
                              +-------------------+
```

## The agent loop

Every user message goes through the same loop. The orchestrator is not a fixed
router with if/else rules - it reasons about the message and the conversation
so far, and decides which tool or tools (zero, one, or several) are relevant.

```
 1. User sends a message (text, and optionally an uploaded image)
              |
              v
 2. Orchestrator (Claude Sonnet 5) reads the message + conversation history
              |
              v
 3. Does answering this require a tool?
              |
      +-------+-------+
      |               |
     NO              YES
      |               |
      v               v
 4a. Answer      4b. Orchestrator selects one or more tools
     directly         and calls them (see tool list below)
      |               |
      |               v
      |          5. Tool executes and returns a structured result
      |               |
      |               v
      |          6. Orchestrator reads the tool result(s)
      |               |
      |               v
      |          7. Does the result suggest another tool call is useful?
      |               |
      |        +------+------+
      |        |             |
      |       YES           NO
      |        |             |
      |        v             |
      |   (loop back to 4b)  |
      |                      v
      +------------->  8. Orchestrator synthesizes everything
                           into one response, in Melkov's voice
                            |
                            v
                       9. Response returned to the frontend
```

Step 7 is what makes this a real loop rather than a single dispatch: the
orchestrator can call more than one tool in the same turn when it judges that
useful. For example, asking Melkov to find artwork of the Roman emperor
Claudius has led it to independently query both the Met and Cleveland museum
tools in the same turn, without either tool call being hardcoded - the
orchestrator decided a second source was worth checking.

## The ten tools

```
                         +----------------------------+
                         |   Orchestrator (Claude)    |
                         +--------------+-------------+
                                        |
        +-------------+-------------+--+--+-------------+-------------+
        |             |             |     |             |             |
        v             v             v     v             v             v
+---------------+ +----------+ +--------+ +--------+ +--------+ +----------+
|  vlm_describe | |   art_   | |  flux_ | |  met_  | | louvre_| | british_ |
|  (Qwen2.5-VL  | |  style_  | | generate| | search | | search | | museum_  |
|   fine-tuned) | | identifier| | (image | |        | |        | |  search  |
|               | |  (CNN,   | |  gen)  | |        | |        | |          |
|               | |  ONNX)   | |        | |        | |        | |          |
+---------------+ +----------+ +--------+ +--------+ +--------+ +----------+

        +-------------+             +----------------+     +---------------+
        |             |             |                |     |               |
        v             v             v                v     v               v
  +----------+  +-----------+ +-----------+   +--------------+  +----------------+
  | cleveland_|  |  local_   | |  art_rag  |   |    (future:  |  | artist_advisor |
  |  search   |  | gallery_  | | (art      |   |  rijksmuseum |  | (technique &   |
  |           |  |  search   | | history)  |   |   search,    |  |  artist tips)  |
  |           |  | (own S3   | |           |   |   art_       |  |                |
  |           |  |  + SQLite)| |           |   | institute_   |  |                |
  +----------+  +-----------+ +-----------+   |   chicago)    |  +----------------+
                                                +--------------+
```

| Tool | What it does | Backed by |
|---|---|---|
| `vlm_describe` | Describes an uploaded painting: subject, style, composition, lighting, color, mood | Qwen2.5-VL-7B, QLoRA fine-tuned on a curated art dataset |
| `art_style_identifier` | Classifies a painting into one of 15 style labels with a top-3 confidence breakdown | EfficientNetV2-S CNN, exported to ONNX |
| `flux_generate` | Generates a new image from a refined text prompt | FLUX |
| `art_rag` | Answers art-history questions with citations from a curated book corpus | Retrieval-augmented generation |
| `met_search` | Searches the Metropolitan Museum of Art's public collection | Met public REST API |
| `louvre_search` | Searches Louvre-attributed artworks | Wikidata SPARQL (the Louvre has no public search API) |
| `british_museum_search` | Searches British Museum-attributed artworks | Wikidata SPARQL (the museum's own SPARQL endpoint is discontinued) |
| `cleveland_search` | Searches the Cleveland Museum of Art's public collection | Cleveland Museum of Art REST API |
| `local_gallery_search` | Falls back to Melkov's own curated gallery when external museum search is weak | SQLite catalog + S3-hosted images, built from the same dataset the VLM and CNN were trained on |
| `artist_advisor` | Gives technique and artistic advice | Curated video sources |

## Design principle: evidence over invention

Every tool returns a structured result, never free text the orchestrator has to
guess the shape of. The museum-search tools (`met_search`, `louvre_search`,
`british_museum_search`, `cleveland_search`) all share the same output contract
- title, artist, date, image URL, object URL, source museum - so the
orchestrator never needs museum-specific logic to use them. On failure
(timeout, malformed response, no matches), a tool returns an empty result list
with an explicit error field. It never fabricates a plausible-looking result to
fill the gap. This same principle governs `art_style_identifier`: its
confidence numbers come from an actual softmax over a real forward pass, not
from the orchestrator inferring a number that sounds right.

## Design principle: two models, two jobs

Melkov is built on two separate LLMs with deliberately different roles:

- **Claude Sonnet 5** is the orchestrator: it holds the conversation, decides
  which tools to call, and writes every user-facing sentence, in Melkov's
  voice.
- **Qwen2.5-VL-7B** (fine-tuned) is a narrow specialist: given an image, it
  returns a structured art description. It is never exposed to the user
  directly, and it never carries the conversation.

This split was not the original plan - it came from observing the fine-tuned
Qwen model hallucinate a confident art description in response to a text-only
question with no image attached. Three epochs of QLoRA fine-tuning on
image-to-description pairs had taught it to always produce that pattern, image
or not. Rather than fight that bias with prompt engineering, the fix was
architectural: keep Qwen strictly as an image-in, structured-description-out
tool, and let a general-purpose model handle everything conversational,
including deciding when Qwen's tool is even relevant.