# MinerU 4.x Lightweight Deployment (LocalAI VLM + Arcane GitOps)

面向私有部署与 **Open WebUI** 的极简 **MinerU 4.x** 解决方案：

1. **极致轻量合一镜像（`ghcr.io/xyonium/mineru-app:latest`）**：
   - 基于 `python:3.12-slim`，非 root（`uid 10001`）运行，精确安装 `mineru[webui]==4.5.6`（**不含 PyTorch、不含 CUDA、不内置模型权重**），体积约 1.2GB；
   - **为什么必须带 `[webui]`**：MinerU **4.5.0 起把 Gradio WebUI 拆到独立包 `mineru-webui`**，基础包 `mineru` 不再包含 `gradio` 等依赖，只装裸 `mineru` 时 `mineru-kit webui` 会立即退出（exit 1）并连带整个 `all` 模式容器崩溃重启。精确 pin 同时保证 `mineru` 与 `mineru-webui` 版本严格一致，并让版本号变更天然击穿 BuildKit 的 pip 层缓存；
   - 单镜像支持 `MINERU_MODE=api | webui | all`，默认 `all` 同时提供 V1 API（`:8000`）与轻量 Gradio WebUI（`:7860`，复用本地 API 不重复占内存），支持 `MINERU_API_KEY` 鉴权与按模式自适应健康检查（`healthcheck.sh`）；
   - 通过内置 **DocVortex** 原生支持 `.pdf`、图片、`.doc/.docx`、`.xls/.xlsx`、`.ppt/.pptx`、`.rtf`、`.odt/.ods/.odp`、`.epub`、`.ofd`、`.html/.mhtml`、`.csv` 等全量常见办公文档。
2. **自定义 LocalAI OCI 后端（`ghcr.io/xyonium/mineru-localai-backend:cuda12` / `:cuda12-v100` / `:cuda13`，`cuda12` 约 5.8 GB）**：
   - **`:cuda12`（同 `:cuda12-v100` / `:cu129`）**：基于 LocalAI v5.1.1 固定 digest，**修复上游 `cuda12-vllm` 误装 `torch 2.13.0+cu130` 导致 V100（`sm_70`）及 CUDA 12.9 驱动无法启动的问题**，在 CI 构建阶段直接固化 `torch==2.10.0+cu129` + `torchvision==0.25.0+cu129` + `torchaudio==2.10.0+cu129` + `vllm==0.19.1`（覆盖 `sm_70..sm_120`，并清理残留 `cu130` 轮子），构建期即在后端自带 venv 中校验 `sm_70` 与真实 import；
   - **`:cuda13`**：面向 CUDA 13 驱动的 `~50KB` 增量叠加层；
   - 两版均内置：`skip_special_tokens:false` 透传、无额外依赖的 vLLM V1 `MinerUNoRepeatNGramLogitsProcessor`（支持抢占恢复重建/截断回滚/幂等/`n=1`）、以及修复旧 OCI 镜像默认 `max_tokens=200` 截断。
3. **动态模型版本发现 + 启动自动向 LocalAI 注册/下载**：
   - `app/bootstrap.py` 启动时直接读取 `mineru.model.registry`，**绝不写死 `2605` 等模型版本号**；
   - 自动调用 LocalAI v5.x API：先安装并验证 `vllm-mineru` 后端就绪（`POST /api/backends/install-external` → 等待完成并二次核验 `GET /backends`），再导入声明式模型 YAML（`POST /models/import`）触发模型下载与注册；
   - 同时保留通用 Webhook 接口（`VLM_SYNC_PROVIDER=webhook` + `VLM_MODEL_SYNC_URL`），方便随时对接自定义模型管理服务。
4. **Arcane GitOps 一键部署（`main` 分支 `deploy/` 目录）**：
   - Arcane 目录同步以 `deploy/compose.yaml` 所在目录为根，天然只同步 `deploy/` 且与源码/CI 保持同一 commit 追溯，无需单独开 `compose` 分支。

---

## 目录结构

```text
.
├── app/                          # 轻量 MinerU 4.x 合一镜像（CPU/ONNX API + WebUI）
│   ├── Dockerfile
│   ├── bootstrap.py              # 动态读取模型清单 + 生成 config.yaml + LocalAI 自动注册/下载
│   ├── entrypoint.sh             # 支持 MINERU_MODE=api | webui | all + MINERU_API_KEY
│   └── healthcheck.sh            # 按 MINERU_MODE 自适应检测 8000(/v1/health) 或 7860(/)
├── localai-backend/              # 自定义 LocalAI vLLM OCI 后端（vllm-mineru）
│   ├── Dockerfile                # 固定 LocalAI v5.1.1 官方 vLLM OCI digest
│   ├── mineru_logits_processor.py
│   └── patch_backend.py
├── localai/                      # LocalAI 模型描述文件（支持手工导入或作参考）
│   ├── mineru2.5-pro-vllm.yaml   # 推荐：vllm-mineru 后端
│   └── mineru2.5-pro-llamacpp.yaml # 备选：stock llama-cpp GGUF
├── deploy/                       # Arcane GitOps 部署目录（Docker Compose >= 2.24）
│   ├── compose.yaml
│   ├── .env.example
│   └── arcane-gitops.json
└── tests/                        # 单元测试（bootstrap、logits processor、patch_backend、manifests）
```

---

## Arcane GitOps 一键部署

### 前置步骤（一次性）

1. 在 Arcane 进入 **Git Syncs → Git Repositories → Add Repository**：
   - **Name**：`xyonium-mineru`（与 [`deploy/arcane-gitops.json`](deploy/arcane-gitops.json) 中的 `gitRepo` 保持一致）
   - **Repository URL**：`https://github.com/xyonium/mineru`
2. 进入 **Projects → Create Project → From Git Repo**（或直接在 **Git Syncs → Import .JSON** 导入 [`deploy/arcane-gitops.json`](deploy/arcane-gitops.json)）：
   - **Branch**：`main`
   - **Compose File Path**：`deploy/compose.yaml`
   - **选项**：开启 `Sync Files`、`Auto Sync`、`Redeploy After Sync`
3. 在 Arcane 项目的 **Environment Variables（Environment Content）** 中填写环境与密钥（**切勿把含密钥的 `deploy/.env` 提交到 Git**；如果密钥含 `$`，按 dotenv 规则转义为 `$$`）：
   ```env
   LOCALAI_URL=https://localai.example.com
   LOCALAI_API_KEY=你的LocalAI密钥（若开启鉴权）
   MINERU_API_KEY=建议设置API密钥保护8000端口
   MINERU_API_BIND=0.0.0.0:8000
   MINERU_WEBUI_BIND=127.0.0.1:7860
   MINERU_MODE=all
   MINERU_SMALL_MODEL_DOWNLOAD_SOURCE=modelscope
   ```

> **安全默认说明**：`deploy/compose.yaml` 默认将端口绑定在 `127.0.0.1`、且 `LOCALAI_URL` 默认为空，避免误暴露公网或误写入陌生实例。

### 首次启动行为

1. 下载轻量 ONNX 小模型到持久化卷 `mineru_data`（仅 `tier=basic`，不下载 VLM 权重）；
2. 检测 LocalAI 是否已安装 `vllm-mineru`，未安装则自动调用 `POST /api/backends/install-external` 并**等待后端安装完成且二次验证就绪**；
3. 检测 LocalAI 是否已注册当前 MinerU 对应的 VLM 模型（如 `MinerU2.5-Pro-2605-1.2B`），未注册则自动 `POST /models/import` 触发 LocalAI 后台下载并注册（默认 `LOCALAI_SYNC_WAIT=false` 不阻塞容器健康检查，首次 VLM 请求需等 LocalAI 后台下载完成；若希望启动时同步等完权重下载，设 `LOCALAI_SYNC_WAIT=true` 并调大 `MINERU_HEALTH_START_PERIOD=30m`）；
4. 启动 MinerU V1 API（`:8000`）与 Gradio WebUI（`:7860`）。

### 升级与模型自动演进

由于 Arcane 的拉取策略在未改 Compose/env 时不会主动重拉同名 `:latest`，推荐在 Arcane 环境变量或 `deploy/.env` 中用不可变 tag / digest 指定 `MINERU_IMAGE`（例如每次构建产出的 `ghcr.io/xyonium/mineru-app:sha-<commit>` 或 `@sha256:...`），变更后触发 Arcane 重新部署。

**版本升级机制（避免“假更新”）**：

- 版本默认精确 pin（如 `mineru[webui]==4.5.6`），每周日定时构建主要用于重跑测试与冒烟检查；构建使用 `provenance: false`，若镜像层无变化，registry 上的外层 manifest digest 也不会变，Arcane **不会反复弹出“假镜像更新”**。
- CI 采用**先构建到本地并冒烟测试（WebUI 依赖、无 torch、CLI 参数），通过后才 `docker push`**。手动 `workflow_dispatch` 试新版时，若上游有破坏性变更，只会在 CI 失败，不会污染 `:latest`。
- 要正式升级 MinerU 版本：修改 `app/Dockerfile` 的 `ARG MINERU_VERSION_SPEC`（或手动触发 workflow 并填 `mineru[webui]==<新版本>`）合并到 `main`。
- 当未来 MinerU 升级新 VLM 版本（如从 `2605` 升至更新版本）时，容器启动脚本会自动向 LocalAI 注册并下载新版本模型。

#### 从 4.4 升级到 4.5（本次升级说明）

- **计算架构不变**：
  - **大模型（VLM，`MinerU2.5-Pro-2605-1.2B`）仍在 LocalAI 的 `vllm-mineru` 后端跑**（vLLM 0.19.1 + torch 2.10.0+cu129 sm_70 补丁），权重、后端镜像、`skip_special_tokens:false` 和 no-repeat n-gram 处理器全部不变，也不会重复下载。
  - **小模型（版面 / OCR / 公式 / 表格 ONNX）仍在 `mineru-app` 容器内用 CPU 跑**。4.5 将小模型仓从 `MinerU-4_models_onnx` 更换为 `MinerU-4.5_models_onnx`（约 **433 MB**，比 4.4 小一半），首次启动会自动下载到持久化卷 `mineru_data`（旧的 4.4 小模型保留不删，便于回滚），首次健康检查就绪约多花 1–2 分钟。
- **输出格式注意**：PDF 裁图默认改为 `.webp`（4.5.4 起 `quality=90`），结果 zip 更小；`middle_json` 升至 `2.1`（视觉块顶层 `bbox` 包含题注，仅取主体需读 `block.body.bbox`）。Content List / Markdown 与 Open WebUI 对接不受影响。
- **回滚**：在 Arcane 环境变量把 `MINERU_IMAGE` 指回旧版本 digest（例如 4.4.6 的 `jcr.savorcare.com/ghcr/xyonium/mineru-app@sha256:0593c671e07ab0685918bdd0c7e17c9c24d83109e54bf19efe33c27e1e40d5ed`）并 Redeploy 即可，卷内旧小模型仍在。

### 超大文档 `task_timeout` 熔断与容器自愈（重要运维说明）

MinerU 4.x（4.4 与 4.5 一致）的 `ExecutionStore` 对两类错误采用**永久内存熔断**（设计意图是防止卡死的同步工作线程继续抢占资源，等待外部编排器重启容器）：

- 单个任务超过 `--task-timeout`（上游默认 `3600s`）→ `_timeout_error` 永久锁死；
- 推理引擎致命错误（`engine_dead`）。

触发后表现：**`/v1/health` 和新任务提交都持续返回 `503`**（响应体 `error.code = "task_timeout"`），但主进程还活着。而 Docker 的 `restart: unless-stopped` **只在进程退出时重启，不会因 `unhealthy` 重启**；同时 Arcane 的 Redeploy/Sync 默认 `forceRecreate=false`、`pullPolicy=missing`，配置没变就不会重建旧容器，且健康检查循环见到 `Unhealthy` 立即报 `failed to deploy project: container ... is unhealthy`。

**本仓库的防护（已内置）**：

1. **容器内看门狗 `app/health_guard.py`（默认开启）**：在 API 首次返回 200 就绪后开始监测：
   - 不可恢复的熔断码（`task_timeout`、`engine_dead`、`model_preload_*` 等）连续命中 `MINERU_WATCHDOG_FATAL_THRESHOLD`（默认 `3` 次 × `10s` = 约 30s 窗口，期间客户端仍能轮询到任务的 `failed` 终态）→ 看门狗退出码 1；
   - 可恢复的瞬时错误（`engine_unavailable`，如 LocalAI 正在加载模型，或短暂连接超时）有 `MINERU_WATCHDOG_TRANSIENT_TIMEOUT`（默认 `300s`）宽限期，不会误杀重启；
   - 看门狗退出触发 `entrypoint.sh` 清理子进程：`SIGTERM` → 最多 `MINERU_SHUTDOWN_GRACE_SECONDS`（默认 `15s`）→ `SIGKILL` 强杀（解决上游 `drain_future` 卡死导致 SIGTERM 不退的问题），容器非零退出后由 `restart: unless-stopped` 自动拉起干净实例（全程约 30–60 秒自愈）。
2. **调大单任务预算 `MINERU_TASK_TIMEOUT`**：compose/Dockerfile 默认 `7200` 秒（2 小时），兼容 2000+ 页巨型文档。注意线上开启了 `MINERU_LLM_AIDED_TITLE_LEVELING=true` 时，后处理标题分级对大文档有额外耗时与 LLM 请求开销（上游对单个标题组不分块且用 OpenAI 默认 600s 超时），超大文档如无需标题分级可在请求或环境中关闭。
3. **Arcane 操作提示**：
   - 普通 Redeploy 在配置未变时不会重建容器；需要强制重建或强制拉取 `:latest` 时，在 Arcane **Redeploy 下拉选项中勾选 `Force recreate` 和 `Pull policy = always`**。
   - 健康检查保持严格：`all` 模式下同时探测 API `/v1/health` 与 WebUI `/`；若新代码上线后容器曾触发熔断，看门狗会自行完成重启恢复，无需人工反复点 Redeploy。

### 通过 Traefik 共用域名（WebUI + API）

MinerU 的 WebUI（`:7860`）与 V1 API（`:8800`）可以挂到同一个域名上，靠路径区分：

| 路径 | 后端 |
| :--- | :--- |
| `/v1/*` | V1 API（`:8800`） |
| 其余（含 `/gradio_api/*`） | Gradio WebUI（`:7860`） |

依据是 MinerU 4.x 的所有 V1 API 都在 `/v1/` 下（见 `/openapi.json`），而 Gradio 使用
`/gradio_api` 和根路径，对 `/v1/*` 返回 404，所以不会冲突。完整配置见
[`deploy/traefik/`](deploy/traefik/)。

> **反代后面必须信任 `X-Forwarded-Proto`**：Traefik 终止 TLS 后以 HTTP 转发，API 会用请求的
> scheme 生成任务里的绝对上传/结果 URL。`deploy/compose.yaml` 默认设置
> `FORWARDED_ALLOW_IPS=192.168.254.0/24,127.0.0.1,::1`（uvicorn 从该变量读取可信代理），
> 这样返回的 URL 才是 `https://mineru.savorcare.com/...`。若缺失，URL 会变成 `http://...`，
> Open WebUI 只对同源 `https://` URL 附带 Bearer key，表现为上传/下载 401。

---

## 手工向 LocalAI 注册（可选）

```bash
# 1. 安装自定义 vllm-mineru OCI 后端（CUDA 12；CUDA 13 改为 :cuda13）
curl -X POST https://localai.example.com/api/backends/install-external \
  -H "Content-Type: application/json" \
  -d '{"uri":"oci://ghcr.io/xyonium/mineru-localai-backend:cuda12","name":"vllm-mineru","alias":""}'

# 2. 导入模型描述文件并触发下载
curl -X POST https://localai.example.com/models/import \
  -H "Content-Type: application/x-yaml" \
  --data-binary @localai/mineru2.5-pro-vllm.yaml
```

### V100 调优结论（实测，2026-12）

硬件：3× Tesla V100-SXM3-32GB（sm_70），驱动 575。

**版本天花板：vLLM 0.19.1 是最后一个自带 sm_70 内核的版本。**
从 v0.20.0 起，官方 wheel 的 `torch_cuda_arch_list` 变成 `7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0`，
sm_70 SASS 消失且**没有可 JIT 的 PTX**（唯一的 `+PTX` 是 12.0），跑到 V100 上就是
`CUDA error: no kernel image is available for execution on the device`。同理 torch 从 2.11 起
cu128/cu129 通道也砍掉了 Volta，只有 **cu126** 还带 sm_70（2.14 是最后一个发 cu126 的版本）。

所以「升级到最新」在 V100 上的实际含义是**自己用 CUDA ≤12.6 源码编译**，而不是换 pin。

**CUDA graph 能开，但没收益**（实测，4 文件/8 文件/16 文件三种并发）：

| 配置 | 启动耗时 | 16 文件总耗时 | 每文件 |
| :--- | ---: | ---: | ---: |
| `enforce_eager: true` | 35 s | 15.34 s | ~940 ms |
| `enforce_eager: false`（graph capture 35+19 张，torch.compile 13.5 s） | 140 s | 15.22 s | ~940 ms |

CUDA graph 在 V100 上确实被完整捕获（日志可见 `Capturing CUDA graphs (decode, FULL) 19/19`），
但对「单图/短输出/高并发」这类 MinerU 负载**吞吐无差别**，只多花 100 秒启动。故保持 eager。

**attention backend**：vLLM 在 sm_70 上只会从 `['TRITON_ATTN', 'FLEX_ATTENTION']` 里选，
默认 `TRITON_ATTN`（FlashAttention / FlashInfer 都要求 sm_80+；社区也报告 FlexAttention 在 V100 上明显更慢）。
实测把 `VLLM_ATTENTION_BACKEND` 设成 FLEX 也不被采纳，默认即可。

**显存/长度参数扫描**（8 与 16 文件并发）：

| gpu_memory_utilization | KV cache | 16 文件总耗时 |
| :--- | ---: | ---: |
| 0.22 | 379,824 tokens | 15.34 s |
| 0.35 | 741,488 tokens | 15.22 s |

并发从 1 → 16，每文件耗时稳定在 ~940 ms，说明 vLLM 已经把这些请求合批，瓶颈是 V100 的算力而不是 KV 容量。
**结论：`0.22` / `max_model_len: 8192` / `float16` 足够，抬高只浪费显存。**

### 自定义 no-repeat n-gram 处理器已向量化

`mineru_logits_processor.py` 原来对每个被禁 token 写一次 `logits[i][t] = -inf`，等于**每步解码每序列
发起 N 次 kernel launch**。现在先收集 `(row, col)` 再一次性 `index_fill_`，整个 batch 只发一次 GPU 操作。
状态维护本来就是增量的（只处理 `processed_len` 之后的新 token），不是 O(n²)。

### 纯文本 PDF 会自动跳过 OCR（无需配置）

MinerU 的 OCR 模式是 `auto`：`force_ocr` 只在 Gradio WebUI 里是一个复选框（默认关闭），
**V1 API 根本没有这个参数**，所以通过 API 调用的一律是自动判断——有文本层就走文本层，不跑 OCR。

实测（同一页，《Scientific American》第 5 页）：

| 输入 | 耗时 | 说明 |
| :--- | ---: | :--- |
| PDF 单页（有文本层） | 3.22 s | 自动跳过 OCR |
| 同一页渲染成 200 dpi PNG（无文本层） | 4.87 s | 必须 OCR，+51% |

所以这一项**没有可调开关，也基本没有额外收益**。

### 最大的隐藏瓶颈：ONNX 只用 4 个线程（GPU 基本闲着）

剖析结果（真实页面、解析进行中采样）：

```text
nvidia-smi utilization.gpu：min 0% / median 0% / max 6%     ← GPU 几乎空闲
docker stats mineru：       ~400% CPU（≈4 核）               ← CPU 才是瓶颈
MinerU 默认：MINERU_INTRA_OP_NUM_THREADS=4, MINERU_INTER_OP_NUM_THREADS=1
```

也就是说 VLM 只是偶尔被调用，**版面/OCR 这些 ONNX 小模型在 CPU 上跑，而且只开了 4 个线程**（28 核机器上浪费了 24 核）。

扫描（模式：intra/inter 线程数；负载：4 份或 8 份文档各 8 页并发）：

| intra / inter | 4 份并发（32 页） | 8 份并发（64 页） |
| :--- | ---: | ---: |
| **4 / 1（MinerU 默认）** | 64 s | **116 s** |
| 8 / 2 | — | — |
| 16 / 4 | 45 s | 85 s |
| **24 / 4** | — | **79 s** ← 最快 |
| 28 / 4 | — | 90 s |
| 28 / 8 | — | 84 s |

单份文档同样受益：8 页从 19.4 s → 14.4 s（intra=24）。

**默认已改为 `intra=16 / inter=4`。** 上线后实测：整本 98 页 **208.7 s → 130.6 s（−37%）**，
而且和 `intra=24` 的 129.7 s 打平——所以**不需要再往上调**，16/4 就是这台机器的甜点。

线上复测（intra=16 / inter=4、concurrency=8）：

| 负载 | 调优前 | 调优后 |
| :--- | ---: | ---: |
| 98 页整本（29 MB） | 208.7 s | **130.6 s** |
| 4 份 × 8 页并发 | 57 s | **38.3 s** |
| 2 份 × 8 页并发 | 26.2 s | **20.2 s** |
| 单页（文本层 PDF） | 3.2 s | 2.3–3.2 s |
| OWUI 端到端（小图，热） | 1.6 s | 1.5 s |

### 真实文档调优结论（98 页杂志，29 MB）

用 `~/ZiniGo/.../Scientific American Chinese Edition` 的真实杂志（98 页）跑出来的数字：

| 负载 | 总耗时 | 每页 | 说明 |
| :--- | ---: | ---: | :--- |
| 1 份 × 8 页 | 18.3 s | 2.29 s | |
| 1 份 × 16 页（VLM 并发 16） | 36.6 s | 2.29 s | 基线 |
| 1 份 × 16 页（VLM 并发 32） | 37.4 s | 2.34 s | 无收益 |
| 1 份 × 16 页（VLM 并发 64） | 33.3 s | 2.08 s | ~9%，在噪声内 |
| **1 份 × 98 页（整本，29 MB）** | **208.7 s** | **2.13 s** | 3.5 分钟/本 |
| **1 份 × 98 页（整本，83 MB）** | **173.2 s** | **1.77 s** | 文件更大反而更快（图多、文本块更密） |
| 2 份 × 8 页 同时 | 26.2 s | **1.63 s** | 多文档并行时 GPU 吃得更满 |
| 4 份 × 8 页 同时 | ~57 s | 1.78 s | 已饱和，不再变快 |

结论：
- **每页约 2.1 s 是单张 V100 的上限**，`MINERU_MODEL_VLM_MAX_CONCURRENCY` 超过 16 没有意义（16→32 不变，64 仅 9% 且在噪声内）。
- 同一份文档内部，MinerU 会按页并行（8 页与 98 页的「每页耗时」几乎相同），所以**大 PDF 不会被串行拖慢**。
- 多份文档同时进来时才需要 job 并发：并发 8 已把 GPU 喂满，再高不涨吞吐，只会拉长单请求延迟。

**默认参数**（已固化）：`MINERU_CONCURRENCY=8`、`MINERU_MODEL_VLM_MAX_CONCURRENCY=16`、`gpu_memory_utilization=0.30`、`enforce_eager=true`。

### 真实 A4 页面下的并发与显存（这一组才可信）

之前的并发数据都是在 96px 小图上测的（每页 ~0.3 s，GPU 根本吃不饱）。用 **1654×2339 的真实 A4 版式页**
重测，每个请求都是不同内容（服务端按 sha256 缓存解析结果，同图会测出假数据）：

| 配置 | 8 页总耗时 | 吞吐 | 单页延迟 |
| :--- | ---: | ---: | ---: |
| `--concurrency 1` | 44.6 / 45.9 s | 0.17–0.18 pages/s | ~45 s（排队） |
| `--concurrency 8` | 14.5–28.2 s | 0.28–0.55 pages/s | 12–18 s |
| 单页（串行冷/热） | 5.8–8.2 s | 0.12–0.17 pages/s | 5.8–8.2 s |

**结论：真实页面上并发带来约 2.5–3× 吞吐，不是小图上的 8–15×**——GPU 在并发 8 时已经饱和，
单页延迟随之从 5.8 s 涨到 12–18 s。小图的“15×”只说明调度不再是瓶颈，不代表真实文档的倍率。

显存（并发 8、8 张真实页）：

| `gpu_memory_utilization` | KV cache | 吞吐 |
| :--- | ---: | ---: |
| 0.22 | 381,024 tokens | 0.45 pages/s |
| **0.30（默认）** | 549,328 tokens | 0.40–0.53 pages/s |
| 0.45 | 1,018,768 tokens | 0.51 pages/s |

三档的差异（0.40–0.53）**落在同一批测量的波动范围内**，所以 KV 不是限制；默认 0.30 只是为了给超大扫描件留余量。

### 预处理/批处理旋钮扫描：无明显收益

- `max_num_batched_tokens: 8192`（默认 2048）→ A4 页面热态 6.1/7.8 s vs 基线 7.6/5.6 s，**噪声内，已回退**（vLLM 本来就有 chunked prefill）。
- `mm_tensor_ipc: torch_shm`、`enable_prefix_caching: false` 两项尚未在生产并发下复测，暂不改默认。

> 注意：服务端按 **文件内容 sha256** 做解析缓存。做并发压测时必须让每个请求内容不同，
> 否则测出来的是缓存命中率（我踩过这个坑：同一张图 8 并发测出 0.6 s，实际是 1 次解析）。

### 真正的瓶颈：API 的 job 并发（不是 GPU，也不是 GPU 数量）

实测发现，MinerU 的 parse server 默认 `--concurrency 1`，**一次只处理一个 job**，
所以多个用户同时上传时是排队的——GPU 在请求间隙基本闲着。

单张 V100、同样的 8 个上传：

| API `--concurrency` | 8 个并发上传总耗时 | 吞吐 |
| :--- | ---: | ---: |
| 1（默认） | 8.42 s | 0.95 files/s |
| **8（现在默认）** | **0.51 s** | **15.0 files/s** |
| 16 | 0.59 s（16 个文件 27 files/s） | 更高 |

单个文件延迟不受影响（0.21 s，与并发无关）。

另外验证过 **多卡并不能替代它**：把 `data_parallel_size` 设为 2（两个 vLLM 引擎分别跑在
GPU0/GPU1）在 concurrency=8 下得到 15.02 files/s，与单卡 15.65 files/s 持平——单张 V100
在这类小图上已经吃满，**提升来自并发调度，不是加卡**。所以默认保持单卡、不开 DP。

可调：`MINERU_CONCURRENCY`（默认 8）。

### 首请求预热（已内置）

MinerU 容器启动后会在后台跑一次极小的真实解析（`app/warmup.py` → `POST /v1/tasks` + PUT + 轮询），
把 LocalAI 的 vLLM 引擎加载（~35 s）提前吃掉，因此**用户上传的第一个文件也是热的**：

```text
[warmup] warming VLM path with one tiny parse (tier=standard) ...
[warmup] warmup finished in 39.1s - the engine is resident, first real parse is warm
第一次真实解析: 1.73 s   （此前是 34.9 s）
```

细节：不阻塞启动（API/WebUI 先对外服务）、失败不影响启动（只记一条日志）、
`MINERU_WARMUP=false` 可关闭、`MINERU_WARMUP_TIER` 可指定预热档位（默认 `standard`）。

复现测速：

```bash
python3 scripts/bench_mineru.py --files 16 --repeat 2
```

### 解析档位（tier）：`standard` 是默认上限，`advanced` 需显式开启

MinerU 4.x 的档位不是"买更多模型"，而是同一套模型的不同 effort：

| tier | effort | 含义（`GET /v1/tiers`） |
| :--- | :--- | :--- |
| `flash` | flash | Fast local text extraction |
| `basic` | medium | Basic parsing with local lightweight models |
| `standard` | high | Standard parsing for most documents |
| `advanced` | **xhigh** | **Advanced parsing for difficult documents** |

PDF/图片可用的档位由 api-server 的 `--tier` **上限**决定，`entrypoint.sh` 读 `MINERU_TIER`
（默认 `standard`），因此默认只开放 `flash/basic/standard`。

`auto` 推荐还会额外按硬件封顶（`model/runtime/tier_recommendation.py`）：
只有当**小模型 ONNX 后端跑在 GPU 上**时才推荐 `advanced`；纯 CPU（本项目默认 `onnx_device: cpu`）
则 12 核以上封顶 `standard`。这不是缺组件——`advanced` 与 `standard` 用的是同一份模型
（`model_tier_for_server_tiers()` 把 advanced 映射回 standard 的模型配置），
差别只在 effort 从 `high` 提到 `xhigh`（更多版面/图片/公式处理）。

想对疑难文档要最好结果，显式抬上限即可（不需要 GPU 给 ONNX）：

```yaml
MINERU_TIER: "advanced"     # 代价：解析更慢
```

### VLM 地址：走内网，别绕 Traefik

`MINERU_MODEL_VLM_SERVER_URL` 默认指向 `http://gpu.savorcare.com:8080/v1`（与 LocalAI 同机时走内网）。
实测每请求延迟：

| 地址 | 延迟 |
| :--- | ---: |
| `https://localai.savorcare.com/v1`（经 Traefik） | **24–25 ms** |
| `http://gpu.savorcare.com:8080/v1`（内网 DNS） | **3.9 ms** |
| `http://192.168.254.70:8080/v1`（直连 IP） | 0.9 ms |

一页文档会发起几十到上百次 VLM 请求，所以默认值取内网 DNS 名——比公网快 6 倍，
又不会因为 IP 变动而失效。设成空字符串则回落到 `${LOCALAI_URL}/v1`。

### 镜像体积说明

`cuda12` 后端曾因 `FROM scratch + COPY` 重新打包而膨胀到 **7.56 GB**。现在在构建期裁掉了
下面这些**已验证可安全删除**的内容，降到 **5.79 GB（约 -23%）**：

| 裁掉的内容 | 未压缩体积 | 说明 |
| :--- | ---: | :--- |
| `/lib`（上游打包的 CUDA 12.8 运行库副本） | 2.2 GB | venv 里的 `nvidia-*` wheel 已提供同等库；实测推理无需它 |
| `flashinfer_cubin` | 1.1 GB | 只含 `sm_75+` 预编译 kernel；V100（`sm_70`）走 Triton 路径 |
| `torch/include`、`torch/share/cmake`、`*.a`、`__pycache__`/`*.pyc` | 约 0.3 GB | 仅构建期需要 |

**不能删的**（删掉后 `import torch` 直接报 `ImportError: libxxx.so`，已逐项实测）：
`cusparselt`、`nccl`、`nvshmem`、`cudnn`、`cublas`、`cusparse`、`cusolver`、`cufft`、
`nvrtc`、`nvjitlink`、`curand`、`cuda_runtime`、`cupti`、`cufile`。

### ⚠️ 安装大后端镜像时的两个坑

1. **不要用缓存代理（如 `jcr.*`）安装后端。** 后端镜像含一个 ~6 GB 的层，代理通常在下载该层时返回
   `504 Gateway Timeout`，安装失败。
2. **失败会连带删除旧后端。** LocalAI 的 `InstallBackend` 会先清空目标目录再下载，一旦下载失败，
   原本可用的 `/backends/vllm-mineru` 就消失了（表现为 MinerU 解析全部报错）。所以升级前请先备份：

   ```bash
   sudo cp -a /var/lib/docker/volumes/localai_backends/_data/vllm-mineru{,.bak}
   ```

如果 ghcr 直连太慢或安装失败，用仓库自带的可续传并行下载器（实测比单连接快 3–10 倍）：

```bash
# 在 Docker 宿主机上执行；4 连接 × 32 MB 分块在 ghcr 上表现最好
python3 scripts/install_localai_backend_fast.py \
  --image xyonium/mineru-localai-backend:cuda12 \
  --target /backends/vllm-mineru \
  --docker-volume localai_backends \
  --workdir /var/tmp/mineru-pull \
  --connections 4 --chunk-mb 32 \
  --restart localai-api-1
```

`--docker-volume` 会让脚本通过一个临时容器解包到 Docker 卷（宿主机上 `/backends` 属于 root，
普通用户无法直接写入），并把属主改成 LocalAI 的 `10001:10001`。

中断后重新执行会自动复用已下载的分块（可续传）。

#### 当本机到 `ghcr` 的 CDN 被墙/超时时

ghcr 的 blob 会 307 跳到 `pkg-containers.githubusercontent.com`，有些机器到这个域是
0 B/s（API 域却是通的）。如果另一台内网机器能下，就在那边下载、再走 LAN 送过去：

```bash
# A 机（能下）：只下载并校验
python3 scripts/install_localai_backend_fast.py \
  --image xyonium/mineru-localai-backend:cuda12 --target /tmp/unused \
  --workdir /var/tmp/mineru-pull --connections 4 --chunk-mb 32 --download-only

# A 机：等待下载完成后自动 rsync 到 B 机并解包重启 LocalAI
bash scripts/handoff_backend_to_gpu.sh
```



---

## Open WebUI 对接配置（v0.12.2+）

在 Open WebUI 管理后台 → **Documents（文档）**：

- **Content Extraction Engine**：`MinerU`
- **Mode**：`Local`
- **MinerU API URL**：`http://mineru:8000`（同 Docker 网络）、`http://gpu.savorcare.com:8800`（内网直连），或经 Traefik 的 `https://mineru.savorcare.com`（推荐；API 路径 `/v1/*` 会自动路由到 8800）
- **MinerU API Key**：与 `MINERU_API_KEY` 一致（若启用）
- **MinerU Params**：`{"tier": "standard"}`
- **MinerU File Extensions**：
  ```text
  pdf,png,jpg,jpeg,webp,bmp,tif,tiff,doc,docx,xls,xlsx,ppt,pptx,rtf,odt,ods,odp,epub,ofd,html,htm,mhtml,mht
  ```
