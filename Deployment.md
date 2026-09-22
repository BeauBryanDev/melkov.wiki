# Deployment

Melkov runs in production at `melkov.tensorgeek.com`, split across several
managed and self-hosted services rather than one machine. The backend VPS is
shared with several other projects, so cost and resource handling shaped
several of the decisions below as much as pure technical fit did.

## Where each piece actually runs

```
                    +--------------------------------+
                    |            Vercel               |
                    |   Frontend (TypeScript, React,   |
                    |    Tailwind CSS, Vite)           |
                    +----------------+-----------------+
                                     |
                          CNAME: melkov.tensorgeek.com
                                     |
                                     v
                    +--------------------------------+
                    |   Nginx + certbot (TLS)          |
                    |   Reverse proxy, AWS EC2          |
                    +----------------+-----------------+
                                     |
                                     v
        +--------------------------------------------------------+
        |         AWS EC2 c6i.xlarge, shared with other          |
        |         projects at /opt/aegis/melkov/                   |
        |                                                           |
        |   Backend: FastAPI + OpenCV + ONNX Runtime                |
        |     - orchestrator (Claude Sonnet 5)                      |
        |     - CNN inference (ONNX Runtime, CPU, no GPU needed)     |
        |     - SQLite gallery metadata (local, read-only)           |
        +--------------------+--------------------+------------------+
                              |                    |
                              v                    v
                +----------------------+  +----------------------+
                |  Hugging Face Space   |  |    AWS S3 (private)   |
                |  (ZeroGPU, Gradio)    |  |   melkov-gallery      |
                |                       |  |   22,258 images       |
                |  Qwen2.5-VL-7B        |  +----------------------+
                |  (fine-tuned VLM)     |
                +----------------------+

                VLM reached via gradio_client from the backend
```

Frontend and backend are deployed independently: the frontend lives on
Vercel, reachable at `melkov.tensorgeek.com` through a CNAME record pointing
at Vercel's infrastructure, while the backend lives on a self-managed AWS
EC2 instance behind Nginx. Nginx terminates TLS (certificates issued and
renewed by certbot) and reverse-proxies requests to the FastAPI process
running in `/opt/aegis/melkov/`.

The EC2 instance itself never runs a GPU workload. The VLM, the only model
that genuinely needs one, is offloaded entirely to a separate Hugging Face
Space on ZeroGPU, reached over the network via `gradio_client`. The CNN
classifier, exported to ONNX specifically to drop its PyTorch dependency
 runs directly on theVPS's CPU through ONNX Runtime , 
small and cheap enough per inference that
it never needed its own GPU allocation at all.

## Why the VLM lives on a separate GPU service

Running a 16 GB fine-tuned VLM checkpoint continuously on a VPS shared with
several other projects was never realistic on a shared instance. ZeroGPU
solves this by attaching a GPU only for the duration of an actual inference
call and releasing it immediately after - the Space sits at zero GPU
utilization between requests, and cost scales with real usage rather than
uptime. The backend treats the Space as an external, versioned API
dependency: a `gradio_client` call out, a structured description back.

## The gallery: S3 for images, SQLite for metadata

Melkov's own fallback gallery 
splits storage across two systems by design, not by accident:

- **Images live in a private S3 bucket** (`melkov-gallery`), the same
  22,258 files produced by the  Bucket access blocks ( IAM Role with S3 actions )
  all public access; the backend reads through a scoped IAM role with
  read-only (`GetObject`) permission. The one-time upload used a separate,
  temporary IAM user with write-only permission to that single bucket,
  deleted once the upload finished - the credentials that wrote the data
  are not the credentials that serve it.
- **Metadata lives in a local SQLite file** (`melkov_gallery.db`), built
  once offline from the same manifest the VLM and CNN were trained on, then
  copied to the VPS. With 22,258 rows that never change after being
  written, a managed database was unnecessary complexity - a single
  indexed, read-only `.db` file sitting next to the backend process answers
  style and artist lookups in milliseconds, with no network round trip and
  no additional AWS service to configure or pay for.

## CI/CD

Deployment is automated with **GitHub Actions**: changes pushed to the
repository trigger a workflow that deploys the updated backend to the EC2
instance whenever it is running. This replaced the earlier manual process
used to seed the gallery's images and database, which - being a one-time
bulk load, not an ongoing code change - was deliberately left as a manual
step rather than folded into the automated pipeline.


The EC2 instance (`c6i.xlarge`, 16 GB RAM / 8 vCPUs, shared across five
projects) is billed at roughly $0.35/hour and is deliberately powered off
overnight rather than left running continuously - a portfolio project has
no need to pay for idle compute around the clock. The VLM's ZeroGPU Space
follows the same principle at a different layer: it bills per-inference GPU
time, not per hour of Space uptime, so it costs nothing while nobody is
talking to Melkov even if the EC2 instance in front of it happens to be up.
The frontend, hosted on Vercel, adds no separate infrastructure cost to
manage at all.