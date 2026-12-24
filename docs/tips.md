# Tips and lessons

What we learned hosting models on this PC (2× RTX 5090, 32 GB each). The `vllm-host` Claude skill
(`~/.claude/skills/vllm-host/`) already follows these. Ask Claude to "host <model> with vllm" and it uses the skill.

## GPU 1

- GPU 1 (PCI `0000:83:00`) fell off the bus twice (`Xid 79`), once under vLLM and once idle (`rustdesk` touched it).
  Both times it took the whole PC down, and GPU 0 got `Xid 154 Node Reboot Required` as collateral.
- It fails even when idle, so this looks like hardware: power cable, PSU headroom (two 5090s can each draw 600 W), or
  the PCIe slot. Reseat it, or remove it.
- Until then: every service uses `device_ids: ["0"]`. Never `count: all`, never tensor parallel.
- Xorg and gnome-shell open both GPUs. An Xorg config limited to GPU 0 (`BusID "PCI:2:0:0"`) would stop the desktop
  from touching GPU 1.

## Memory sizing

- Weights ≈ parameters × bytes: bf16 = 2, FP8 = 1, int4 ≈ 0.55. A 27B model in bf16 is 52 GiB and fits no single
  card here. FP8 is ~28 GiB and *just* fits.
- `scripts/size.py ORG/NAME --ctx N` in the skill reads the real per-dtype sizes from Hugging Face and gives a verdict.
  On Qwen3.8-27B-FP8 it predicted 1.5 GiB for KV; vLLM measured 1.54 GiB.
- `--gpu-memory-utilization` is a fraction of the **total** card, and vLLM refuses to start if that much isn't free.
  With 25 GB held by someone else, the default 0.9 fails at once.
- Hybrid models (Qwen3.5/3.8: 16 of 64 layers are full attention) need very little KV per token, about 64 KiB. 16k of
  context costs ~1 GiB.
- Tight fits: `--enforce-eager` (saves ~1 GiB of CUDA-graph memory), `--language-model-only` (skips the vision
  encoder, 1.1 GiB here), short `--max-model-len`, low `--max-num-seqs`.
- Small models don't need 0.9. Qwen2.5-0.5B with 32k context at 0.25 still had 507k KV tokens.

## vLLM gotchas

- **Thinking models:** without `--reasoning-parser qwen3`, `<think>…</think>` leaks into `content`. `smoke.sh` fails
  on that. Clients can turn thinking off with `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`.
- **First request is slow** (20–60 s warm-up). Measure speed on the second request.
- **Stale logs:** a re-used container keeps the last run's logs. Use `docker logs --since <StartedAt>`.
- **Check architecture support** in the local image before downloading 30 GB:
  `docker run --rm --entrypoint python3 vllm/vllm-openai:latest -c "from vllm.model_executor.models.registry import ModelRegistry as R; print('<Arch>' in R.get_supported_archs())"`.
- **Pre-download weights** with `hf download` inside the vLLM image, in the background, before clearing the GPU.
  That keeps others' downtime short and avoids health-check timeouts. Speed here: ~1 GB/min.
- **Cache files are root-owned** (written by containers). Delete through a container:
  `docker run --rm -v ~/.cache/huggingface/hub:/hub --entrypoint rm vllm/vllm-openai:latest -rf -- /hub/models--ORG--NAME`.
- A `refs/main` snapshot without weight files is fine. Blobs are shared by hash and are not downloaded again.

## Exposing a model publicly

- vLLM has **no auth by default**. Set `VLLM_API_KEY` (env, not `--api-key` on the command line, where `docker
  inspect` would show it). `/health` stays open, which the healthcheck needs.
- Keep vLLM on `127.0.0.1`. Put nginx in front for the page and the proxy, with `proxy_buffering off` so tokens stream.
- nginx: resolve the upstream per request (`resolver 127.0.0.11` + `set $upstream ...`). Otherwise nginx refuses to
  start while the model is down and loops after every reboot.
- Run cloudflared in the same compose network and route to `extella-web:80`, not to `localhost` or the LAN IP.
- A DNS-only A record to a private IP (`10.36.40.102`) only works inside the LAN. The tunnel replaces it with a CNAME.
- Cloudflare closes responses that send nothing for 100 s (524). At ~28 tok/s, long non-streamed answers hit that,
  so clients should stream.
- Keep tokens out of chat and out of git: `.env`, `.env.vllm` are gitignored, and `*.example` files hold empty values.

## Shared machine etiquette

- Other teams' containers live here (intelib, proctoring, qShield, judge0…). Before stopping one, list it, use
  `docker stop` (never `rm`), and write down the `docker start` line to restore it.
- Many ports are taken (8000, 3000, 8080, 8088…). Check `ss -ltn` and the compose file before picking one.
  `scripts/recon.sh` in the skill shows GPUs, GPU processes, ports and cached models in one go.
