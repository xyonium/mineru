# Traefik integration

MinerU publishes two ports on the Docker host:

| Port | Service |
| --- | --- |
| `7860` | Gradio WebUI (for humans) |
| `8800` | V1 API (what Open WebUI calls; all routes live under `/v1`) |

Both are exposed behind **one hostname** (`mineru.savorcare.com`), split by path:

| Path | Backend |
| --- | --- |
| `/v1/*` | V1 API on `:8800` (`PathPrefix(/v1/)`) |
| everything else (including `/gradio_api/*`) | Gradio WebUI on `:7860` |

This is unambiguous because every MinerU V1 API endpoint is under `/v1` (see
`/openapi.json`), while Gradio serves its endpoints under `/gradio_api` and the root path.
The WebUI returns 404 for `/v1/*`.

Pick **one** of the two approaches below, depending on where Traefik runs.

---

## A. Traefik on a different host (current setup) — file provider

Traefik watches a dynamic-config directory (`/opt/traefik/dynamic` on our reverse-proxy
host). Copy [`mineru.yml`](mineru.yml) there.

It routes `mineru.savorcare.com/v1/*` to the API at `http://gpu.savorcare.com:8800` and
everything else on that host to the WebUI at `http://gpu.savorcare.com:7860`. It
deliberately does **not** set a `certResolver`, so the routers reuse the default
certificate store (`tls.yml` → `/certs/savorcare.com/fullchain.pem`). Traefik hot-reloads
file-provider changes, so no restart is needed.

> **TLS termination + generated URLs**: Traefik terminates HTTPS and sends plain HTTP to
> the API. The API builds absolute upload/result URLs from the request scheme, so it must
> trust `X-Forwarded-Proto` from the proxy (`FORWARDED_ALLOW_IPS` in `deploy/compose.yaml`,
> default `192.168.254.0/24,127.0.0.1,::1`). Otherwise task responses point at
> `http://mineru.savorcare.com/...` and Open WebUI stops sending its Bearer key (it only
> attaches credentials to `https://` same-origin URLs) → 401 on upload/download.

```bash
scp deploy/traefik/mineru.yml eli@dockerno1:/tmp/mineru.yml
ssh eli@dockerno1 'docker run --rm -v /opt/traefik/dynamic:/d \
  -v /tmp/mineru.yml:/src/mineru.yml:ro alpine \
  sh -c "cp /src/mineru.yml /d/mineru.yml && chown root:root /d/mineru.yml"'
```

Verify:

```bash
curl -s http://127.0.0.1:8080/api/http/routers    | grep mineru   # on the Traefik host
curl -sI https://mineru.savorcare.com/ | head -n 1                 # WebUI -> 200
curl -s https://mineru.savorcare.com/v1/health                    # API   -> 200
curl -sI https://mineru.savorcare.com/v1/health | head -n 1
```

Open WebUI can therefore use `https://mineru.savorcare.com` as its MinerU API base URL
(it appends `/v1/tasks` and friends itself) without any direct route to the GPU host.

> Keep the file provider copy in sync with this directory. Traefik's own config is not
> under GitOps, so this repo copy is the source of truth.

---

## B. Traefik on the same Docker daemon — container labels

Only use this when Traefik and the MinerU container share a Docker daemon, because the
Docker provider discovers routers from container labels. Merge the following into the
`mineru` service of `deploy/compose.yaml` and add the `networks` block at the bottom.

Conventions match the other services on the host: `websecure` + `web` routers, no
`certresolver` (default TLS store), explicit backend port, `reverse-proxy` network.

```yaml
services:
  mineru:
    labels:
      - "traefik.enable=true"
      - "traefik.docker.network=reverse-proxy"

      # WebUI (:7860)
      - "traefik.http.routers.mineru.rule=Host(`mineru.savorcare.com`)"
      - "traefik.http.routers.mineru.entrypoints=websecure"
      - "traefik.http.routers.mineru.service=mineru-webui"
      - "traefik.http.routers.mineru.priority=100"
      - "traefik.http.routers.mineru.tls=true"
      - "traefik.http.routers.mineruhttp.rule=Host(`mineru.savorcare.com`)"
      - "traefik.http.routers.mineruhttp.entrypoints=web"
      - "traefik.http.routers.mineruhttp.service=mineru-webui"
      - "traefik.http.routers.mineruhttp.middlewares=mineru-https-redirect"
      - "traefik.http.routers.mineruhttp.priority=100"
      - "traefik.http.services.mineru-webui.loadbalancer.server.port=7860"

      # V1 API (:8000 inside the container, published as 8800 on the host).
      # Same host, narrower path rule -> higher priority than the WebUI router.
      - "traefik.http.routers.mineruapi.rule=Host(`mineru.savorcare.com`) && PathPrefix(`/v1/`)"
      - "traefik.http.routers.mineruapi.entrypoints=websecure"
      - "traefik.http.routers.mineruapi.service=mineru-api"
      - "traefik.http.routers.mineruapi.priority=200"
      - "traefik.http.routers.mineruapi.tls=true"
      - "traefik.http.services.mineru-api.loadbalancer.server.port=8000"

      - "traefik.http.middlewares.mineru-https-redirect.redirectscheme.scheme=https"
      - "traefik.http.middlewares.mineru-https-redirect.redirectscheme.permanent=true"
    networks:
      - default
      - reverse-proxy

networks:
  reverse-proxy:
    external: true
```

If a stale router keeps a hostname alive after you remove a container, remember that
Traefik's Docker provider only forgets it once the container itself is deleted (a stopped
container still holds its labels and yields `502`).
