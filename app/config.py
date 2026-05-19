from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    app_public_base_url: str = ""

    asr_provider: str = "funasr"
    asr_model: str = "iic/SenseVoiceSmall"
    asr_device: str = "cpu"

    bigmodel_api_key: str = ""
    bigmodel_base_url: str = "https://open.bigmodel.cn"
    bigmodel_asr_model: str = "glm-asr-2512"

    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com"
    aliyun_asr_model: str = "paraformer-v2"
    aliyun_asr_diarization_enabled: bool = True
    aliyun_asr_speaker_count: int = 0
    aliyun_asr_language_hints: str = "zh,en"
    aliyun_asr_poll_interval_seconds: float = 2.0
    aliyun_asr_timeout_seconds: int = 900

    threed_speaker_repo: str = ""

    voiceprint_enabled: bool = True
    voiceprint_python: str = ""
    voiceprint_repo: str = ""
    voiceprint_model_id: str = "iic/speech_campplus_sv_zh-cn_16k-common"
    voiceprint_threshold: float = 0.82
    voiceprint_margin_threshold: float = 0.08
    voiceprint_max_sample_seconds: float = 45.0
    voiceprint_min_speaker_seconds: float = 8.0
    voiceprint_max_speaker_seconds: float = 30.0
    voiceprint_dir: Path = Path(__file__).resolve().parents[1] / "data" / "voiceprints"

    llm_provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"

    auth_session_days: int = 14
    admin_username: str = "admin"
    admin_password: str = "change-me"
    registration_enabled: bool = True
    registration_invite_code: str = ""
    max_upload_mb: int = 300
    job_worker_count: int = 1

    project_root: Path = Path(__file__).resolve().parents[1]
    upload_dir: Path = project_root / "data" / "uploads"
    result_dir: Path = project_root / "data" / "results"
    export_dir: Path = project_root / "data" / "exports"
    db_path: Path = project_root / "data" / "app.sqlite3"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
