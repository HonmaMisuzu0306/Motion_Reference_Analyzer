from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: int = Field(default=1, ge=1, le=1)
    dino_model_path: str = ""

    @field_validator("dino_model_path", mode="before")
    @classmethod
    def clean_dino_model_path(cls, value):
        if value is None:
            return ""
        return str(value).strip()
