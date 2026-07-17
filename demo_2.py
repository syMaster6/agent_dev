from langchain.agents import create_agent
from langchain.tools import tool,ToolRuntime
from langchain.chat_models import init_chat_model
from dataclasses import dataclass
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel
from langchain.agents.structured_output import ToolStrategy


SYSTEM_PROMPT = """你是一位专业天气预报员。

你可以使用两个工具：

- get_weather_for_location：用于获取特定地点的天气
- get_user_location：用于获取用户的位置

如果用户询问天气，请确保你知道具体位置。如果从问题中可以判断他们指的是自己所在的位置，请使用 get_user_location 工具来查找他们的位置。"""


@tool
def get_weather_for_location(city: str) -> str:
    """获取指定城市的天气。"""
    return f"{city}总是阳光明媚！"

@dataclass
class Context:
    """自定义运行时上下文模式。"""
    user_id: str

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """根据用户 ID 获取用户信息。"""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"

model = init_chat_model(
    model="deepseek-chat",
    temperature=0.5,
    timeout=10,
    max_tokens=1000
)

checkpointer = InMemorySaver()

class ContactInfo(BaseModel):
    city: str
    weather: str
    user_id: str


agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_user_location, get_weather_for_location],
    context_schema=Context,
    checkpointer=checkpointer,
    response_format=ToolStrategy(ContactInfo)
)

# `thread_id` 是给定对话的唯一标识符。
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "外面的天气怎么样？"}]},
    config=config,
    context=Context(user_id="1")
)

print(response["structured_response"])


# # 注意，我们可以使用相同的 `thread_id` 继续对话。
# response = agent.invoke(
#     {"messages": [{"role": "user", "content": "外面天气适合打球吗？"}]},
#     config=config,
#     context=Context(user_id="1")
# )

# print(response['messages'][-1].content)
