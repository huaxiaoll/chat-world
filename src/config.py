import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")
    MODEL_NAME: str = os.getenv("MODEL_NAME", "qwen3-8b")

    @classmethod
    def validate(cls) -> bool:
        if not cls.API_KEY:
            raise ValueError("OPENAI_API_KEY 未设置，请检查 .env 文件")
        return True
