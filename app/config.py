from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Groq
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # Pipeline
    DOCS_INPUT_DIR: str = "./data/sample_invoices"
    OUTPUTS_DIR: str = "./data/outputs"
    OCR_CONFIDENCE_THRESHOLD: float = 0.6

    class Config:
        env_file = ".env"

settings = Settings()
