# vLLM model hosting

Services are in `compose.yaml`. Start one at a time: `docker compose up -d <service>`, never a bare `docker compose up -d`.
GPU 1 is faulty: every service must use `device_ids: ["0"]`.

## Qwen3.8-27B-FP8 (public API)

`qwen3.8-27b-fp8-server` serves an OpenAI-compatible API on `127.0.0.1:8002`. `extella-web` (nginx, `10.36.40.102:8004`)
serves the usage page `extella-web/index.html` at `/` and proxies `/v1/*` and `/health` to it. `extella-tunnel` (cloudflared, token `TUNNEL_TOKEN` in `.env`)
publishes `extella-web` as `https://extella.ailab-sdu.com`.
Qwen needs all of GPU 0, so stop `intelib-restore-intelib-llm-1` first.

Every request needs the key from `.env.vllm` (`VLLM_API_KEY`): `Authorization: Bearer <key>`. Only `/health` is open.

```python
from openai import OpenAI
c = OpenAI(base_url="https://extella.ailab-sdu.com/v1", api_key="<VLLM_API_KEY>")
for ch in c.chat.completions.create(model="Qwen/Qwen3.8-27B-FP8", stream=True,
                                    messages=[{"role": "user", "content": "hi"}]):
    print(ch.choices[0].delta.content or "", end="")
```

Use `stream=True` for long answers: Cloudflare drops responses that send nothing for 100 s (error 524), and the model makes
~28 tokens/s.

## Deploy (Cloudflare Tunnel)

1. Zero Trust -> Networks -> Tunnels -> the `extella` tunnel. Its token goes in `.env` as `TUNNEL_TOKEN=...`.
2. Public Hostname: `extella.ailab-sdu.com`, type `HTTP`, URL `extella-web:80`.
3. `cp .env.vllm.example .env.vllm` and set `VLLM_API_KEY` to a long random value (e.g. `openssl rand -hex 32`).
4. `docker compose up -d qwen3.8-27b-fp8-server extella-web extella-tunnel`
5. Check: `docker compose logs --tail 20 extella-tunnel` shows "Registered tunnel connection";
   `https://extella.ailab-sdu.com/health` returns 200 and `/v1/models` without a key returns 401.

More in `docs/`: [STATUS](docs/STATUS.md), [operations](docs/operations.md), [tips](docs/tips.md).

Stop and give GPU 0 back: `docker update --restart=no qwen3.8-27b-fp8-vllm && docker compose stop extella-tunnel extella-web qwen3.8-27b-fp8-server && docker start intelib-restore-intelib-llm-1`.
