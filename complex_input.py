from pydantic import BaseModel, Field
from typing import Literal
from langchain.tools import tool
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="deepseek-chat",
    temperature=0.7,
)

class WeatherInput(BaseModel):
    location: str = Field(description="City name or coordinates")
    unit:Literal["celsius","fahrenheit"] = Field(
        default="celsius",
        description="Temperature unit"
    )
    include_forecast:bool = Field(
        default=False,
        description="Whether to include a weather forecast"
    )

@tool(args_schema=WeatherInput)
def get_weather(location:str, unit:str = "celsius", include_forecast:bool = False) -> str:
    """Get current weather and optional forecast."""
    temp = 22 if unit == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {unit[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result
 
model_with_tools = model.bind_tools([get_weather])

response = model_with_tools.invoke("纽约天气怎么样？我要华氏度，并告诉我未来五天")

print(response.content)
print(response.tool_calls)


# tool_result = get_weather.invoke(
#     response.tool_calls[0]["args"]
# )
tool_result = tool.invoke(
    response.tool_calls[0]["args"]
)

print(tool_result)

