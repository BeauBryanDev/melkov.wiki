<html><head></head><body><h1>Tech Stack</h1>
<p>This page lists the technologies and external APIs Melkov is built on,
without version numbers - see the repository's dependency files for exact
pinned versions.</p>
<h2>Backend</h2>
<ul>
<li>Python</li>
<li>FastAPI</li>
<li>Pydantic</li>
<li>OpenCV</li>
<li>ONNX Runtime</li>
<li>SQLite</li>
</ul>
<h2>Frontend</h2>
<ul>
<li>TypeScript</li>
<li>React</li>
<li>Tailwind CSS</li>
<li>Vite</li>
</ul>
<h2>External APIs</h2>
<p>Melkov integrates six external services, each behind its own tool (see
<a href="https://claude.ai/chat/Architecture">Architecture</a> for how the orchestrator decides when to call
each one):</p>
<pre><code>                    +-------------------------+
                    |     Melkov backend        |
                    +-------------+-------------+
                                  |
      +---------+---------+------+------+---------+---------+
      |         |         |             |         |         |
      v         v         v             v         v         v
  +-------+ +--------+ +--------+  +--------+ +--------+ +--------+
  |  Met  | |Cleveland| |Wikidata|  | NVIDIA | |Hugging | |YouTube |
  |  API  | |Museum   | |SPARQL  |  | (build.| | Face   | | Data   |
  |       | |API      | |        |  |nvidia) | |        | | API    |
  +-------+ +--------+ +--------+  +--------+ +--------+ +--------+
</code></pre>

Service | Used for | Auth
-- | -- | --
Metropolitan Museum of Art API | met_search | No key required
Cleveland Museum of Art API | cleveland_search | No key required
Wikidata (SPARQL) | louvre_search and british_museum_search 
 both museums' own APIs are either nonexistent or discontinued, 
so Wikidata serves as a proxy source (see Agent Orchestration) | No key required
NVIDIA (build.nvidia.com) | flux_generate - image generation | API key
Hugging Face | Reaching the fine-tuned VLM's Space (vlm_describe), via gradio_client | API key
YouTube Data API | artist_advisor - technique and tutorial video results | API key


<p>Two of the six services (Met, Cleveland) expose native, actively maintained
REST search endpoints. Wikidata covers two museums whose own APIs could not
be used directly - the Louvre has no public search endpoint, and the British
Museum's SPARQL endpoint is confirmed discontinued. NVIDIA, Hugging Face,
and YouTube each require an API key, unlike the three museum-data sources.</p></body></html># Tech Stack

This page lists the technologies and external APIs Melkov is built on,
without version numbers - see the repository's dependency files for exact
pinned versions.

## Backend

- Python
- FastAPI
- Pydantic
- OpenCV
- ONNX Runtime
- SQLite

## Frontend

- TypeScript
- React
- Tailwind CSS
- Vite

## External APIs

Melkov integrates six external services, each behind its own tool (see
[[Architecture](https://claude.ai/chat/Architecture)](Architecture) for how the orchestrator decides when to call
each one):

```
                    +-------------------------+
                    |     Melkov backend        |
                    +-------------+-------------+
                                  |
      +---------+---------+------+------+---------+---------+
      |         |         |             |         |         |
      v         v         v             v         v         v
  +-------+ +--------+ +--------+  +--------+ +--------+ +--------+
  |  Met  | |Cleveland| |Wikidata|  | NVIDIA | |Hugging | |YouTube |
  |  API  | |Museum   | |SPARQL  |  | (build.| | Face   | | Data   |
  |       | |API      | |        |  |nvidia) | |        | | API    |
  +-------+ +--------+ +--------+  +--------+ +--------+ +--------+
```

| Service | Used for | Auth |
|---|---|---|
| Metropolitan Museum of Art API | `met_search` | No key required |
| Cleveland Museum of Art API | `cleveland_search` | No key required |
| Wikidata (SPARQL) | `louvre_search` and `british_museum_search` - both museums' own APIs are either nonexistent or discontinued, so Wikidata serves as a proxy source No key required |
| NVIDIA (build.nvidia.com) | `flux_generate` - image generation | API key |
| Hugging Face | Reaching the fine-tuned VLM's Space (`vlm_describe`), via `gradio_client` | API key |
| YouTube Data API | `artist_advisor` - technique and tutorial video results | API key |

Two of the six services (Met, Cleveland) expose native, actively maintained
REST search endpoints. Wikidata covers two museums whose own APIs could not
be used directly - the Louvre has no public search endpoint, and the British
Museum's SPARQL endpoint is confirmed discontinued. NVIDIA, Hugging Face,
and YouTube each require an API key, unlike the three museum-data sources.
