# Traefik integration

MinerU publishes two ports on the Docker host:

| Port | Service |
| --- | --- |
| `7860` | Gradio WebUI (for humans) |
| `8800` | V1 API (what Open WebUI calls) |

Pick **one** of the two approaches below, depending on where Traefik runs.

---

## A. Traefik on a different host (current setup) — file provider

Traefik watches a dynamic-config directory (`/opt/traefik/dynamic` on our reverse-proxy
host). Copy [`mineru.yml`](mineru.yml) there.

It routes `mineru.savorcare.com` to `http://gpu.savorcare.com:7860` and deliberately does
**not** set a `certResolver`, so the router reuses the default certificate store
(`tls.yml` → `/certs/savorcare.com/fullchain.pem`). Traefik hot-reloads file-provider
changes, so no restart is needed.

```bash
scp deploy/traefik/mineru.yml eli@dockerno1:/tmp/mineru.yml
ssh eli@dockerno1 'docker run --rm -v /opt/traefik/dynamic:/d \
  -v /tmp/mineru.yml:/src/mineru.yml:ro alpine \
  sh -c "cp /src/mineru.yml /d/mineru.yml && chown root:root /d/mineru.yml"'
```

Verify:

```bash
curl -s http://127.0.0.1:8080/api/http/routers    | grep mineru   # on the Traefik host
curl -sI https://mineru.savorcare.com | head -n 1
```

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
      - "traefik.http.routers.mineruhttp.rule=Host(`mineru.savorcare.com`)"
      - "traefik.http.routers.mineruhttp.entrypoints=web"
      - "traefik.http.routers.mineruhttp.service=mineru-webui"
      - "traefik.http.routers.mineruhttp.middlewares=mineru-https-redirect"
      - "traefik.http.services.mineru-webui.loadbalancer.server.port=7860"

      # V1 API (:8000 inside the container, published as 8800 on the host)
      - "traefik.http.routers.mineruapi.rule=Host(`mineru-api.savorcare.com`)"
      - "traefik.http.routers.mineruapi.entrypoints=websecure"
      - "traefik.http.routers.mineruapi.service=mineru-api"
      - "traefik.http.routers.mineruapihttp.rule=Host(`mineru-api.savorcare.com`)"
      - "traefik.http.routers.mineruapihttp.entrypoints=web"
      - "traefik.http.routers.mineruapihttp.service=mineru-api"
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
