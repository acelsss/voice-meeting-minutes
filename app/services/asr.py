import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from app.config import settings
from app.models import TranscriptSegment
from app.services.audio import get_ffmpeg_binary


class ASRError(RuntimeError):
    pass


def create_transcriber():
    provider = settings.asr_provider.lower()
    if provider in {"aliyun_paraformer", "dashscope_paraformer", "paraformer_v2"}:
        return AliyunParaformerTranscriber()
    if provider == "bigmodel":
        return BigModelASRTranscriber()
    if provider == "funasr":
        return FunASRTranscriber()
    raise ASRError(f"未知 ASR_PROVIDER：{settings.asr_provider}")


class FunASRTranscriber:
    def __init__(self) -> None:
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ASRError(
                "未安装 FunASR。请先执行 `pip install funasr modelscope torch torchaudio`。"
            ) from exc

        self._model = AutoModel(
            model=settings.asr_model,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device=settings.asr_device,
            trust_remote_code=True,
        )
        return self._model

    def transcribe(self, wav_path: str) -> List[TranscriptSegment]:
        model = self._load_model()
        try:
            result = model.generate(
                input=wav_path,
                cache={},
                language="auto",
                use_itn=True,
                batch_size_s=60,
                merge_vad=True,
                merge_length_s=15,
            )
        except Exception as exc:
            raise ASRError(f"FunASR 转写失败：{exc}") from exc

        return parse_funasr_result(result)


class BigModelASRTranscriber:
    max_chunk_seconds = 25

    def transcribe(self, wav_path: str) -> List[TranscriptSegment]:
        if not settings.bigmodel_api_key:
            raise ASRError("未配置 BIGMODEL_API_KEY，无法调用 GLM-ASR-2512。")

        chunks = self._split_audio(Path(wav_path))
        segments: List[TranscriptSegment] = []
        for index, chunk in enumerate(chunks):
            text = self._transcribe_chunk(chunk)
            if text:
                segments.append(
                    TranscriptSegment(
                        speaker="speaker_01",
                        start=index * self.max_chunk_seconds,
                        end=(index + 1) * self.max_chunk_seconds,
                        text=text,
                    )
                )
        return segments

    def _split_audio(self, wav_path: Path) -> List[Path]:
        ffmpeg = get_ffmpeg_binary()
        if not ffmpeg:
            raise ASRError("GLM-ASR-2512 长音频测试需要 ffmpeg 切片，但当前环境不可用。")

        work_dir = Path(tempfile.mkdtemp(prefix="bigmodel-asr-"))
        pattern = work_dir / "chunk_%03d.mp3"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(wav_path),
            "-f",
            "segment",
            "-segment_time",
            str(self.max_chunk_seconds),
            "-reset_timestamps",
            "1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(pattern),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True)
        if completed.returncode != 0:
            raise ASRError(completed.stderr.strip() or "音频切片失败")
        return sorted(work_dir.glob("chunk_*.mp3"))

    def _transcribe_chunk(self, chunk_path: Path) -> str:
        url = f"{settings.bigmodel_base_url.rstrip('/')}/api/paas/v4/audio/transcriptions"
        headers = {"Authorization": f"Bearer {settings.bigmodel_api_key}"}
        with chunk_path.open("rb") as audio_file:
            files = {"file": (chunk_path.name, audio_file, "audio/mpeg")}
            data = {"model": settings.bigmodel_asr_model, "stream": "false"}
            try:
                response = requests.post(url, headers=headers, files=files, data=data, timeout=120)
            except requests.RequestException as exc:
                raise ASRError(f"GLM-ASR-2512 请求失败：{exc}") from exc

        if response.status_code >= 400:
            raise ASRError(f"GLM-ASR-2512 返回错误 {response.status_code}：{response.text}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise ASRError(f"GLM-ASR-2512 返回非 JSON：{response.text[:500]}") from exc

        text = payload.get("text") or payload.get("result") or payload.get("content")
        if isinstance(text, list):
            text = "\n".join(str(item) for item in text)
        if not text:
            text = str(payload)
        return clean_sensevoice_text(str(text))


class AliyunParaformerTranscriber:
    def transcribe(self, wav_path: str) -> List[TranscriptSegment]:
        if not settings.dashscope_api_key:
            raise ASRError("未配置 DASHSCOPE_API_KEY，无法调用阿里 Paraformer-v2。")

        if wav_path.startswith(("http://", "https://", "oss://")):
            file_url = wav_path
        else:
            audio_path = Path(wav_path)
            file_url = self._upload_temp_file(audio_path)
        task_id = self._submit_task(file_url)
        results = self._wait_for_task(task_id)
        transcription_url = self._pick_transcription_url(results)
        payload = self._download_transcription(transcription_url)
        return parse_aliyun_paraformer_result(payload)

    @property
    def _base_url(self) -> str:
        return settings.dashscope_base_url.rstrip("/")

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {settings.dashscope_api_key}"}

    def _upload_temp_file(self, audio_path: Path) -> str:
        policy_url = f"{self._base_url}/api/v1/uploads"
        headers = {**self._headers(), "Content-Type": "application/json"}
        params = {"action": "getPolicy", "model": settings.aliyun_asr_model}
        try:
            response = requests.get(policy_url, headers=headers, params=params, timeout=60)
        except requests.RequestException as exc:
            raise ASRError(f"获取阿里临时上传凭证失败：{exc}") from exc
        if response.status_code >= 400:
            raise ASRError(f"获取阿里临时上传凭证失败 {response.status_code}：{response.text}")

        try:
            policy = response.json()["data"]
        except (ValueError, KeyError) as exc:
            raise ASRError(f"阿里临时上传凭证返回异常：{response.text[:500]}") from exc

        key = f"{policy['upload_dir']}/{audio_path.name}"
        with audio_path.open("rb") as audio_file:
            files = {
                "OSSAccessKeyId": (None, policy["oss_access_key_id"]),
                "Signature": (None, policy["signature"]),
                "policy": (None, policy["policy"]),
                "x-oss-object-acl": (None, policy["x_oss_object_acl"]),
                "x-oss-forbid-overwrite": (None, policy["x_oss_forbid_overwrite"]),
                "key": (None, key),
                "success_action_status": (None, "200"),
                "file": (audio_path.name, audio_file),
            }
            try:
                upload_response = requests.post(policy["upload_host"], files=files, timeout=(60, 900))
            except requests.RequestException as exc:
                raise ASRError(f"上传音频到阿里临时 OSS 失败：{exc}") from exc
        if upload_response.status_code != 200:
            raise ASRError(
                f"上传音频到阿里临时 OSS 失败 {upload_response.status_code}：{upload_response.text}"
            )

        return f"oss://{key}"

    def _submit_task(self, file_url: str) -> str:
        url = f"{self._base_url}/api/v1/services/audio/asr/transcription"
        headers = {
            **self._headers(),
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
            "X-DashScope-OssResourceResolve": "enable",
        }
        parameters: Dict[str, Any] = {
            "channel_id": [0],
            "disfluency_removal_enabled": False,
            "timestamp_alignment_enabled": True,
            "diarization_enabled": settings.aliyun_asr_diarization_enabled,
            "language_hints": [
                item.strip()
                for item in settings.aliyun_asr_language_hints.split(",")
                if item.strip()
            ],
        }
        if settings.aliyun_asr_speaker_count >= 2:
            parameters["speaker_count"] = settings.aliyun_asr_speaker_count

        data = {
            "model": settings.aliyun_asr_model,
            "input": {"file_urls": [file_url]},
            "parameters": parameters,
        }
        try:
            response = requests.post(url, headers=headers, json=data, timeout=60)
        except requests.RequestException as exc:
            raise ASRError(f"提交阿里 Paraformer-v2 任务失败：{exc}") from exc
        if response.status_code >= 400:
            raise ASRError(f"提交阿里 Paraformer-v2 任务失败 {response.status_code}：{response.text}")

        try:
            payload = response.json()
            task_id = payload["output"]["task_id"]
        except (ValueError, KeyError) as exc:
            raise ASRError(f"阿里 Paraformer-v2 提交结果异常：{response.text[:500]}") from exc
        return str(task_id)

    def _wait_for_task(self, task_id: str) -> List[Dict[str, Any]]:
        url = f"{self._base_url}/api/v1/tasks/{task_id}"
        deadline = time.monotonic() + settings.aliyun_asr_timeout_seconds
        headers = self._headers()

        while time.monotonic() < deadline:
            try:
                response = requests.post(url, headers=headers, timeout=60)
            except requests.RequestException as exc:
                raise ASRError(f"查询阿里 Paraformer-v2 任务失败：{exc}") from exc
            if response.status_code >= 400:
                raise ASRError(f"查询阿里 Paraformer-v2 任务失败 {response.status_code}：{response.text}")

            try:
                payload = response.json()
                output = payload["output"]
            except (ValueError, KeyError) as exc:
                raise ASRError(f"阿里 Paraformer-v2 查询结果异常：{response.text[:500]}") from exc

            status = output.get("task_status")
            if status == "SUCCEEDED":
                return [item for item in output.get("results", []) if isinstance(item, dict)]
            if status not in {"PENDING", "RUNNING"}:
                raise ASRError(f"阿里 Paraformer-v2 任务失败：{payload}")
            time.sleep(settings.aliyun_asr_poll_interval_seconds)

        raise ASRError("阿里 Paraformer-v2 任务超时。")

    def _pick_transcription_url(self, results: List[Dict[str, Any]]) -> str:
        errors = []
        for item in results:
            if item.get("subtask_status") == "SUCCEEDED" and item.get("transcription_url"):
                return str(item["transcription_url"])
            if item.get("subtask_status") == "FAILED":
                errors.append(f"{item.get('code', 'FAILED')}: {item.get('message', '')}")
        detail = "; ".join(errors) if errors else str(results)
        raise ASRError(f"阿里 Paraformer-v2 未返回可下载转写结果：{detail}")

    def _download_transcription(self, transcription_url: str) -> Dict[str, Any]:
        try:
            response = requests.get(transcription_url, timeout=120)
        except requests.RequestException as exc:
            raise ASRError(f"下载阿里 Paraformer-v2 转写结果失败：{exc}") from exc
        if response.status_code >= 400:
            raise ASRError(f"下载阿里 Paraformer-v2 转写结果失败 {response.status_code}：{response.text}")
        try:
            return response.json()
        except ValueError as exc:
            raise ASRError(f"阿里 Paraformer-v2 转写结果不是 JSON：{response.text[:500]}") from exc


def clean_sensevoice_text(text: str) -> str:
    text = re.sub(r"<\|[^>]+?\|>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_funasr_result(result: Any) -> List[TranscriptSegment]:
    if not result:
        return []

    records: List[Dict[str, Any]]
    if isinstance(result, dict):
        records = [result]
    elif isinstance(result, list):
        records = [item for item in result if isinstance(item, dict)]
    else:
        return [TranscriptSegment(text=clean_sensevoice_text(str(result)))]

    segments: List[TranscriptSegment] = []
    for record in records:
        sentence_info = record.get("sentence_info") or record.get("sentences") or []
        if sentence_info:
            for item in sentence_info:
                text = clean_sensevoice_text(str(item.get("text", "")))
                if not text:
                    continue
                start = _millis_to_seconds(item.get("start"))
                end = _millis_to_seconds(item.get("end"))
                speaker = item.get("spk") or item.get("speaker") or "speaker_01"
                segments.append(TranscriptSegment(speaker=str(speaker), start=start, end=end, text=text))
            continue

        text = clean_sensevoice_text(str(record.get("text", "")))
        if text:
            segments.extend(split_plain_text(text))

    return segments


def _millis_to_seconds(value: Any):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 1000 if number > 1000 else number


def split_plain_text(text: str) -> List[TranscriptSegment]:
    sentences = [item.strip() for item in re.split(r"(?<=[。！？!?])\s*", text) if item.strip()]
    if not sentences:
        return []
    return [TranscriptSegment(text=sentence) for sentence in sentences]


def parse_aliyun_paraformer_result(payload: Dict[str, Any]) -> List[TranscriptSegment]:
    segments: List[TranscriptSegment] = []
    for transcript in payload.get("transcripts", []):
        if not isinstance(transcript, dict):
            continue
        sentences = transcript.get("sentences") or []
        for item in sentences:
            if not isinstance(item, dict):
                continue
            text = clean_sensevoice_text(str(item.get("text", "")))
            if not text:
                continue
            speaker_id = item.get("speaker_id")
            speaker = _format_speaker_id(speaker_id)
            segments.append(
                TranscriptSegment(
                    speaker=speaker,
                    start=_millis_to_seconds(item.get("begin_time")),
                    end=_millis_to_seconds(item.get("end_time")),
                    text=text,
                )
            )
        if not sentences:
            text = clean_sensevoice_text(str(transcript.get("text", "")))
            if text:
                segments.extend(split_plain_text(text))

    return segments


def _format_speaker_id(value: Any) -> str:
    try:
        return f"speaker_{int(value) + 1:02d}"
    except (TypeError, ValueError):
        return "speaker_01"
