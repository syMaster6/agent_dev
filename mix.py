from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent, AgentState
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

model = init_chat_model(
    model="deepseek-chat",
    model_provider="deepseek",
    temperature=0.7
)

@dataclass
class UserContext:
    user_id:str
    role:str


class CustomState(AgentState):
    current_task: str

store = InMemoryStore()

checkpointer = InMemorySaver()

@tool
def get_current_user(
    runtime: ToolRuntime
) -> str:
    """ 获取当前登录用户"""
    user_id = runtime.context.user_id
    role = runtime.context.role
    return f"user_id={user_id},role={role}"

    
@tool
def get_current_state(
    runtime: ToolRuntime
) -> str:
    """查看当前Agent状态 """
    messages = runtime.state["messages"]
    return f"当前聊天消息数量:{len(messages)}"

@tool
def save_preference(preference:str,runtime:ToolRuntime)->str:
    """保存用户长期偏好"""
    user_id = runtime.context.user_id
    runtime.store.put( ("users",),user_id,{"preference":preference } )
    return "偏好保存成功"

@tool
def get_preference(runtime:ToolRuntime)->str:
    """获取用户长期偏好"""
    user_id = runtime.context.user_id
    data = runtime.store.get(("users",),user_id)
    if data:
        return str(data.value)

    return "没有记录"

agent=create_agent(
    model=model,

    tools=[
        get_current_user,
        get_current_state,
        save_preference,
        get_preference
    ],

    state_schema=CustomState,
    store=store,
    checkpointer=checkpointer,
    context_schema=UserContext,
    system_prompt="""
    你是一个用户助手。

    如果用户询问身份，调用get_current_user。

    如果用户询问历史状态，调用get_current_state。

    如果用户要求记住偏好，调用save_preference。

    如果用户询问以前的偏好，调用get_preference。
    """
    )

config = {
    "configurable":{
        "thread_id":"chat_001"
    }
}

context = UserContext(
    user_id="001",
    role="VIP"
)

result1 = agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"以后回答希望详细一点"
            }
        ],

        "current_task":"保存用户偏好"
    },
    config = config,
    context = context
)
for msg in result1["messages"]:
    print("================")
    print(type(msg))
    print(msg)


result2=agent.invoke(

    {
        "messages":[
            {
                "role":"user",
                "content":"我的回答习惯是什么?"
            }
        ]
    },
    config = config,
    context = context
)
for msg in result2["messages"]:
    print("================")
    print(type(msg))
    print(msg)


