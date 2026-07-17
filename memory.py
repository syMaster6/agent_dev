from langchain.chat_models import init_chat_model
from langchain.tools import tool,ToolRuntime
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore
from typing import Any

model = init_chat_model(
    model = "deepseek-chat",
    model_provider="deepseek",
    temperature = 0.7
)

@tool
def save_info(user_id:str,user_info:dict[str,Any],runtime:ToolRuntime)-> str:
    """保存用户信息"""
    store = runtime.store
    store.put(("users",),user_id,user_info)
    return f"已保存用户信息: {user_info}"

@tool
def get_info(user_id:str,runtime:ToolRuntime)-> str:
    """获取用户信息"""
    store = runtime.store
    user_info = store.get(("users",),user_id)
    return f"用户信息: {user_info.value}"if user_info else "未找到用户信息"

store = InMemoryStore()

agent = create_agent(
    model=model,
    tools=[save_info,get_info],
    store = store,
    system_prompt="你是一个用户信息管理助手。规则：1. 当用户要求保存用户信息时，必须调用 save_info 工具。2. 当用户要求查询用户信息时，必须调用 get_info 工具。3. 不允许自己编造用户信息。"
)
result1=agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"保存用户信息，用户ID为123，信息为{'name':'Alice','age':30}"
            }
        ]
    }
)
print(result1["messages"][-1].content)

result2=agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"获取用户ID为123的信息"
            }
        ]
    }
)
print(result2)
