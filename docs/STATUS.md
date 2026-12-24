# Status

Last checked: 2026-12-24. Numbers below are from that check unless a date says otherwise.

## Running now

| What | Where | State |
|---|---|---|
| `qwen3.8-27b-fp8-server`: vLLM 0.20.1, `Qwen/Qwen3.8-27B-FP8` | GPU 0, `127.0.0.1:8002` | Up 35 h, healthy; 633 chat requests in the last 36 h |
| `extella-web`: nginx with the usage page + proxy | `10.36.40.102:8004` (LAN), `extella-web:80` (Docker) | Up |
| `extella-tunnel`: cloudflared | 4 connections to Cloudflare | Up |
| Public URL | `https://extella.ailab-sdu.com` | `/` 200, `/health` 200, `/v1` 401 without key, 200 with key |

Model settings: `--language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
--max-model-len 16384 --max-num-seqs 4
--gpu-memory-utilization 0.95 --enforce-eager`.
Measured: weights 27.64 GiB, KV cache 21,845–22,528 tokens (about one full 16k request at a time), ~28–31 tok/s for a
single request, GPU 0 at 31.2 of 32.6 GB.

## Not running / waiting on someone

- **`intelib-restore-intelib-llm-1` has been stopped since 2026-12-21** to free GPU 0. It probably backs intelib's AI
  features (`intelib-genai`, `intelib-litellm`), so those are likely degraded. Both models can't fit on GPU 0 at once.
  Restore steps are in [operations.md](operations.md#give-gpu-0-back-to-intelib).
- **GPU 1 is unusable.** It fell off the PCIe bus (`Xid 79`) on 2026-12-21 16:55 during a vLLM start, and again on
  2026-12-22 04:19 while idle. Each time the PC went down. Nothing is pinned to it, but Xorg still opens it. It
  needs a hardware check (power cable, PSU, slot). See [tips.md](tips.md#gpu-1).
- **Not committed:** `compose.yaml` (`extella-web`, `extella-tunnel`, API key), `extella-web/`, `README.md`, `docs/`,
  `.env_example`, `.env.vllm.example`, `.gitignore`. The Qwen service itself is in commit `79ca199`.
- **Stale config in this compose file:** `sentiment-server` is pinned to `device_ids: ["1"]`, and `qwen3-vl-server` uses
  `count: all` with `CUDA_VISIBLE_DEVICES=0,1`. Neither is running. Fix them before starting either.

## What was done

**2026-12-21**
- Found that the `superpowers` plugin was installed but disabled (`false` in `~/.claude/settings.json`).
- Wrote the `vllm-host` Claude skill (`~/.claude/skills/vllm-host/`): recon, sizing, compose template, launch, smoke
  test, troubleshooting.
- Live evals of the skill on Qwen2.5-0.5B and gemma-4-E4B. During one, GPU 1 crashed the PC. After that the skill
  uses GPU 0 only, and GPU 0 is cleared before each launch.
- `Qwen/Qwen3.8-27B` in bf16 is 51.7 GiB and doesn't fit on one 32 GB card. Chose the official FP8 checkpoint
  (28.7 GiB, ~27.6 GiB without the vision encoder) and got it running.
- Added an API key (`.env.vllm`, `VLLM_API_KEY`), then nginx with an instructions page (`extella-web/index.html`).

**2026-12-22**
- PC went down again (GPU 1, Xid 79). Restarted Qwen and fixed nginx, which had refused to start while Qwen was down.
- Created the `extella` Cloudflare tunnel (`extella-tunnel`, token in `.env`). The old DNS-only A record for `extella`
  (pointing at `10.36.40.102`) was replaced by the tunnel route.

**2026-12-24**
- Checked everything end to end and wrote these docs.
- Turned on tool calling (`--enable-auto-tool-choice --tool-call-parser qwen3_coder`). Tested through the public URL:
  structured `tool_calls` (plain and streaming), a tool-result round trip, and normal chat without tools.

## Skill evals

| Eval | With skill | Without skill |
|---|---|---|
| 1. gemma-4-E4B for the OpenAI client | pass (port 8002, KV 527k tokens) | pass (port 8005) |
| 2. Qwen2.5-0.5B, port 8000 taken | pass on GPU 0, moved to 8002 (iteration 2) | not run |
| 3. Qwen3.8-27B fp16 (added later) | not run as an eval; done live (above) | not run |

Eval 1 didn't tell the two runs apart: the test rules already said "GPU 1 only" (later "GPU 0 only"), which was the
main trap. Workspace: `~/projects_ailab/vllm-host-workspace/`.
