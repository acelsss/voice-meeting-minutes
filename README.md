# Voice Meeting Minutes

一个面向中文会议场景的在线会议转录、纪要生成与声纹识别 Demo。

它最初来自一个很朴素的需求：公司会议很多，会议纪要整理很耗时间；钉钉、飞书等现成工具能做转写和总结，但在一些场景下不够灵活，尤其是想把说话人和公司内部人员声纹对应起来时，现成产品未必满足。所以这个项目尝试用开源组件和大模型 API，搭一个可以自己部署、自己迭代的会议纪要系统。

> 当前项目仍是 MVP / Demo，不建议直接当成生产级会议系统使用。它更适合验证“如果不用现成会议转录软件，自己搭一套是否可行”。

## 功能特性

- 上传会议音频，后台异步转写。
- 支持长音频任务，页面关闭后重新登录仍可找回进度。
- 自动生成结构化会议纪要。
- 导出 Word、Markdown、TXT。
- 支持多人登录与任务隔离。
- 管理员可查看全部测试任务。
- 自动区分说话人，例如 `speaker_01`、`speaker_02`。
- 支持声纹库：添加人员、上传人员声纹样本。
- 尝试将 `speaker_xx` 自动匹配为真实姓名。
- 支持人工校正说话人名称。
- 点击声纹最高候选人可快速保存为对应人员。
- 导出文件会同步使用人工校正后的姓名。
- 部署在子路径下也可运行，例如 `/voice-meeting/`。
- 云端 ASR 拉取音频使用临时 token URL，避免裸音频地址长期暴露。

## 适合谁用

这个项目比较适合这些场景：

- 公司内部有较多会议录音，需要快速生成会议纪要。
- 想要一个可以自己控制数据、模型和部署方式的会议转写工具。
- 想验证“自动转写 + 会议纪要 + 说话人区分 + 声纹识别”这条产品路线。
- 现成会议软件能转写，但说话人识别或声纹能力不满足内部需求。
- 想基于 FastAPI / SQLite / ASR API / LLM API 做一个可二次开发的轻量系统。

不太适合这些场景：

- 对声纹识别准确率有强合规要求。
- 要求生产级权限、审计、加密、容灾和运维能力。
- 要做法律、医疗、金融等高风险场景的正式记录依据。

## 当前技术栈

| 模块 | 当前实现 |
| --- | --- |
| Web/API | FastAPI |
| 前端 | 原生 HTML/CSS/JavaScript |
| 数据库 | SQLite |
| 后台任务 | ThreadPoolExecutor + SQLite 持久化任务状态 |
| 音频处理 | ffmpeg / imageio-ffmpeg |
| ASR | 阿里 Paraformer-v2，兼容智谱 GLM-ASR-2512、本地 FunASR |
| 说话人区分 | 优先使用 ASR 返回的 speaker 信息 |
| 声纹匹配 | 3D-Speaker / CAM++ embedding |
| 纪要生成 | DeepSeek OpenAI-compatible Chat Completions |
| 文档导出 | python-docx |

## 工作流

```text
用户登录
  -> 上传会议音频
  -> 创建后台任务
  -> ASR 转写
  -> 说话人区分
  -> 声纹库匹配
  -> 生成会议纪要
  -> 生成 Word 导出
  -> 页面查看 / 下载 / 人工校正
```

声纹匹配的当前逻辑：

```text
人员声纹样本
  -> 转 16k 单声道 WAV
  -> 提取 CAM++ embedding
  -> 保存到声纹库

会议任务完成后
  -> 按 speaker 聚合音频片段
  -> 提取 speaker embedding
  -> 和声纹库人员 embedding 计算相似度
  -> 分数超过阈值才自动命名
  -> 否则保留 speaker_xx，交给人工确认
```

## 快速开始

### 1. 创建环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. 配置 `.env`

至少需要配置管理员账号和你要使用的 ASR / LLM API key。

```bash
ADMIN_USERNAME=admin
ADMIN_PASSWORD=change-this-password
REGISTRATION_ENABLED=true
REGISTRATION_INVITE_CODE=your-invite-code

ASR_PROVIDER=aliyun_paraformer
DASHSCOPE_API_KEY=your-dashscope-api-key
ALIYUN_ASR_MODEL=paraformer-v2

LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

如果没有配置 DeepSeek API key，系统会生成一个本地模板纪要，方便先验证上传和转写流程。

### 3. 启动服务

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

首次启动会初始化 SQLite 数据库，并创建 `.env` 中配置的管理员账号。

## ASR 配置

### 阿里 Paraformer-v2

当前默认推荐使用阿里 Paraformer-v2：

```bash
ASR_PROVIDER=aliyun_paraformer
DASHSCOPE_API_KEY=your-dashscope-api-key
ALIYUN_ASR_MODEL=paraformer-v2
ALIYUN_ASR_DIARIZATION_ENABLED=true
ALIYUN_ASR_SPEAKER_COUNT=0
ALIYUN_ASR_LANGUAGE_HINTS=zh,en
```

服务器部署时建议配置公网访问地址：

```bash
APP_PUBLIC_BASE_URL=https://your-domain.com/voice-meeting
```

这样阿里 ASR 可以通过临时 token URL 拉取音频。token 只保存 hash 和过期时间，外部不能通过裸 URL 直接访问音频。

### 智谱 GLM-ASR-2512

```bash
ASR_PROVIDER=bigmodel
BIGMODEL_API_KEY=your-bigmodel-api-key
BIGMODEL_ASR_MODEL=glm-asr-2512
```

GLM-ASR-2512 对单次音频大小和时长有限制，项目里做了分段转写适配。

### 本地 FunASR

```bash
ASR_PROVIDER=funasr
ASR_MODEL=damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
```

需要额外安装：

```bash
pip install funasr modelscope torch torchaudio
```

本地模型首次运行会下载模型，耗时较长。

## 声纹识别配置

声纹能力基于 3D-Speaker / CAM++。推荐把重依赖放在单独虚拟环境里，避免把主 Web 服务环境撑得太重。

### 1. 克隆 3D-Speaker

```bash
git clone https://github.com/modelscope/3D-Speaker.git /tmp/3D-Speaker
```

### 2. 创建声纹环境

```bash
python3 -m venv /opt/voiceprint-venv
/opt/voiceprint-venv/bin/pip install -U pip
/opt/voiceprint-venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
/opt/voiceprint-venv/bin/pip install modelscope soundfile scipy numpy tqdm addict yapf requests pyyaml
```

### 3. 配置 `.env`

```bash
VOICEPRINT_ENABLED=true
VOICEPRINT_PYTHON=/opt/voiceprint-venv/bin/python
VOICEPRINT_REPO=/tmp/3D-Speaker
VOICEPRINT_MODEL_ID=iic/speech_campplus_sv_zh-cn_16k-common
VOICEPRINT_THRESHOLD=0.82
VOICEPRINT_MARGIN_THRESHOLD=0.08
VOICEPRINT_MAX_SAMPLE_SECONDS=45
VOICEPRINT_MIN_SPEAKER_SECONDS=8
VOICEPRINT_MAX_SPEAKER_SECONDS=30
```

声纹样本建议：

- 每个人 30-60 秒。
- 尽量使用和会议录音相同的设备。
- 尽量接近真实会议的说话方式，不要太像朗读播音。
- 一个成员最好录多段样本，覆盖不同设备和场景。
- 当前 MVP 对远场、噪声、重叠说话的鲁棒性有限。

## API 概览

```text
POST /api/auth/login
POST /api/auth/register
POST /api/auth/logout
GET  /api/auth/me

POST /api/jobs
GET  /api/jobs
GET  /api/jobs/{job_id}
PATCH /api/jobs/{job_id}/speaker-label

GET  /api/jobs/{job_id}/exports/minutes.docx
GET  /api/jobs/{job_id}/exports/minutes.md
GET  /api/jobs/{job_id}/exports/transcript.txt

GET    /api/voiceprints/people
POST   /api/voiceprints/people
PATCH  /api/voiceprints/people/{person_id}
DELETE /api/voiceprints/people/{person_id}
POST   /api/voiceprints/people/{person_id}/samples
```

## 部署提示

这个项目可以直接用 `uvicorn` 跑，也可以用 systemd + Nginx 反向代理部署。

如果部署在子路径，例如：

```text
https://your-domain.com/voice-meeting/
```

需要配置：

```bash
APP_PUBLIC_BASE_URL=https://your-domain.com/voice-meeting
```

服务器内存较小时建议：

```bash
JOB_WORKER_COUNT=1
```

声纹模型建议使用单独 venv，并在业务低峰测试。

## 当前局限

这个项目目前仍然比较简陋，主要限制包括：

- ASR 准确率依赖外部模型，专业术语、嘈杂环境会明显影响效果。
- 说话人区分依赖 ASR / diarization 结果，重叠说话时容易混。
- 声纹匹配目前是 MVP 级别，跨设备、远场、朗读与自然说话差异会显著影响分数。
- 纪要生成依赖 LLM，可能遗漏信息或生成不稳定，需要人工复核。
- 权限系统比较轻量，还没有团队、组织、审计日志等生产功能。
- SQLite 适合 Demo 和小规模测试，大规模部署建议替换为 PostgreSQL。
- 前端是原生实现，够用但还不是完整产品级体验。

## Roadmap

- 从已确认的会议 speaker 反向加入声纹库。
- 一个人支持多声纹样本，并使用 Top-K / score normalization 做匹配。
- 增加 VAD、去静音、重叠说话过滤和音频质量评估。
- 对比 CAM++、ECAPA-TDNN、ERes2Net 等声纹模型。
- 加入术语表、热词、人员名单和公司内部词库。
- 支持任务重新生成纪要和重新跑声纹匹配。
- 增加团队空间、角色权限和审计日志。
- 增加任务队列，例如 Redis / Celery / RQ。
- 支持 PostgreSQL、对象存储和更完整的部署脚本。
- 优化前端交互和移动端体验。
- 增加测试集和评测页面，持续比较不同 ASR / 声纹模型效果。

## 安全说明

- 不要把 `.env`、API key、真实会议录音、导出文件提交到 GitHub。
- 当前项目默认把上传音频、结果文件和 SQLite 数据库放在 `data/` 下。
- 建议生产部署前增加 HTTPS、访问控制、备份策略、日志脱敏和权限审计。
- 声纹识别只适合作为辅助标注，不应直接作为身份认证依据。

## 许可证

如果你准备正式开源，建议补充一个明确的开源协议，例如 MIT、Apache-2.0 或 AGPL-3.0。当前仓库尚未内置 LICENSE 文件。
