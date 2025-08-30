from pydantic import Field, BaseModel


class AddressAlignmentRequest(BaseModel):
    message: str | None = Field(description='地址文本信息')


class AddressAlignmentResponse(BaseModel):
    province: str | None = Field(description='省份')
    city: str | None = Field(description='城市')
    district: str | None = Field(description='区县')
    town: str | None = Field(description='乡/镇/街道')
    detail: str | None = Field(description='详细地址')
