from typing import List, Optional

from openai import OpenAI

from app.config import settings
from app.models import TranscriptSegment


class LLMError(RuntimeError):
    pass


def generate_minutes(segments: List[TranscriptSegment], source_name: Optional[str] = None) -> str:
    transcript = format_transcript(segments)
    if not transcript.strip():
        return "暂无可生成纪要的转写内容。"

    if settings.llm_provider.lower() != "deepseek" or not settings.deepseek_api_key:
        return local_template_minutes(transcript)

    source_hint = f"音频文件名：{source_name}\n\n" if source_name else ""
    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    try:
        response = client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是专业的中文会议纪要助手。请根据逐字稿输出结构化 Markdown，"
                        "包含会议摘要、讨论要点、核心结论、待办事项、责任人、风险与未决问题。"
                        "不要编造日期、参会人或责任人；只能使用逐字稿和文件名中能确定的信息。"
                        "无法确定的信息请写“未明确”。不要输出寒暄语。"
                    ),
                },
                {"role": "user", "content": f"{source_hint}逐字稿：\n{transcript}"},
            ],
            temperature=0.2,
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as exc:
        raise LLMError(f"DeepSeek 纪要生成失败：{exc}") from exc

    return normalize_markdown(response.choices[0].message.content or "")


def format_transcript(segments: List[TranscriptSegment]) -> str:
    lines = []
    for segment in segments:
        prefix = segment.speaker
        if segment.start is not None and segment.end is not None:
            prefix = f"{prefix} [{_fmt_time(segment.start)}-{_fmt_time(segment.end)}]"
        lines.append(f"{prefix}: {segment.text}")
    return "\n".join(lines)


def local_template_minutes(transcript: str) -> str:
    return (
        "# 会议纪要\n\n"
        "> 未配置 DeepSeek API Key，以下为本地模板纪要。配置 `.env` 后可生成智能纪要。\n\n"
        "## 会议摘要\n\n"
        "已完成音频转写，等待大模型根据逐字稿生成摘要。\n\n"
        "## 讨论要点\n\n"
        "- 请配置 `DEEPSEEK_API_KEY` 后重新生成。\n\n"
        "## 核心结论\n\n"
        "- 暂无自动提取结论。\n\n"
        "## 待办事项\n\n"
        "- 暂无自动提取待办。\n\n"
        "## 风险与未决问题\n\n"
        "- 当前结果仅包含逐字稿，未启用大模型纪要生成。\n\n"
        "## 原始逐字稿\n\n"
        f"```text\n{transcript}\n```"
    )


def _fmt_time(seconds: float) -> str:
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def normalize_markdown(content: str) -> str:
    text = content.strip()
    if text.startswith("```markdown"):
        text = text[len("```markdown"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text
