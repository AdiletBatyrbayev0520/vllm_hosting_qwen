# Operations

Run everything from the repo root. Start services by name. A bare `docker compose up -d` would also start
`qwen3-vl-server` and `sentiment-server`, which use the broken GPU 1.

## Check that it's up

```bash
docker compose ps qwen3.8-27b-fp8-server extella-web extella-tunnel
curl -s -o /dev/null -w '%{http_code}\n' https://extella.ailab-sdu.com/health        # 200
curl -s -o /dev/null -w '%{http_code}\n' https://extella.ailab-sdu.com/v1/models     # 401 (no key) is correct
bash ~/.claude/skills/vllm-host/scripts/smoke.sh 8002 "$(sed -n 's/^VLLM_API_KEY=//p' .env.vllm)"
nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv
```

Where a failure is:

| Symptom | Where to look |
|---|---|
| Public URL times out / Cloudflare 1033 | `docker logs --tail 20 extella-tunnel` (no "Registered tunnel connection" = connector down or bad token) |
| Cloudflare 502 | `extella-web` is down, or the dashboard route isn't `extella-web:80` |
| `/` is 200 but `/health` is 502 | Qwen is down or still loading: `docker logs --tail 30 qwen3.8-27b-fp8-vllm` |
| 401 with a key | Wrong key, or `.env.vllm` changed without recreating the Qwen container |
| 524 on long answers | Client isn't streaming. Cloudflare drops responses that send nothing for 100 s |

## Start after a reboot

`extella-web` and `extella-tunnel` restart on their own (`restart: unless-stopped`). Qwen has no restart policy on
purpose: a GPU fault should not loop. Start it by hand:

```bash
docker compose up -d --no-deps qwen3.8-27b-fp8-server
T=$(docker inspect qwen3.8-27b-fp8-vllm --format '{{.State.StartedAt}}')
docker logs -f --since "$T" qwen3.8-27b-fp8-vllm   # wait for "Application startup complete" (~1-2 min)
```

Use `--since`. Without it you see the previous run's "startup complete" and think it's ready.
After a crash, check which GPU failed first: `journalctl -k -b -1 | grep -E 'Xid|fallen off'`.

## Give GPU 0 back to intelib

The two can't run together. Qwen uses ~31 GB and intelib-llm ~25 GB of the 32 GB card.

```bash
docker compose stop extella-tunnel extella-web qwen3.8-27b-fp8-server
nvidia-smi --query-gpu=index,memory.used --format=csv            # GPU 0 back near 0
docker start intelib-restore-intelib-llm-1
docker inspect intelib-restore-intelib-llm-1 --format '{{.State.Health.Status}}'   # healthy after ~40 s
```

Back to Qwen: `docker stop intelib-restore-intelib-llm-1`, then
`docker compose up -d qwen3.8-27b-fp8-server extella-web extella-tunnel`.

## Rotate the API key

```bash
(umask 077; printf 'VLLM_API_KEY=%s\n' "$(openssl rand -hex 32)" > .env.vllm)
docker compose up -d --no-deps --force-recreate qwen3.8-27b-fp8-server   # ~1.5 min downtime
```

Every user needs the new key. `cat .env.vllm` shows it. Don't paste it into chats or commit it.

## Change the instructions page

Edit `extella-web/index.html`. It's mounted read-only, so the change is live on the next page load. After editing
`extella-web/nginx.conf`, run `docker compose restart extella-web`.

## Change model settings

Edit the `command:` of `qwen3.8-27b-fp8-server` in `compose.yaml`, then
`docker compose up -d --no-deps qwen3.8-27b-fp8-server`. Memory is tight. Before raising `--max-model-len` or
`--max-num-seqs`, run
`python3 ~/.claude/skills/vllm-host/scripts/size.py Qwen/Qwen3.8-27B-FP8 --ctx <len> --util 0.95`.
