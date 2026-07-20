from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent, AgentState
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

model = init_chat_model(
    model = "deepseek-chat",
    model_provider = "deepseek",
    temperature = 0.7
)

@dataclass
class UserContext:
    user_id:str
    role:str

context = UserContext(
    user_id="001",
    role = "vip"
)

class CurrentState(AgentState):
    current_task:str




@tool
def get_user_info(runtime:ToolRuntime)->str:
    """获取当前登录用户的信息和任务"""
    user_id = runtime.context.user_id
    role = runtime.context.role
    task = runtime.state.get("current_task","当前没有任务")
    return f"user_id ={user_id},role = {role},task = {task}"

@tool
def save_user_preference(runtime:ToolRuntime,preference:str)->str:
    """保存用户偏好，比如用户说喜欢什么类型的回复"""
    user_id = runtime.context.user_id
    runtime.store.put(("users",),user_id,{"preference":preference})
    return "保存成功"

@tool
def get_user_preference(runtime:ToolRuntime)->str:
    """获取用户偏好"""
    user_id = runtime.context.user_id
    data = runtime.store.get(("users",),user_id)
    if data:
        return str(data.value)
    return "获取成功"

store = InMemoryStore()

agent = create_agent(
    model = model,
    tools = [get_user_info,save_user_preference,get_user_preference],
    state_schema = CurrentState,
    context_schema = UserContext,
    checkpointer = InMemorySaver(),
    store =store,
    system_prompt=
    """ 你是用户助手。
        回答用户问题前：
        如果用户存在长期偏好，请调用 get_user_preference 查询。
    """
)

config1 = {
    "configurable":{
        "thread_id":"1"
    }
}

config2 = {
    "configurable":{
        "thread_id":"2"
    }
}

result2 = agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"我喜欢更骚气的回复"
            }
        ],
    },
    config = config1,
    context = context
)
for msg in result2["messages"]:
    print(type(msg))
    print(msg.content)
    print("========================")

result1 = agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"获取我的信息，并告诉我我有什么任务（用我的长期回复喜好）"
            }
        ],
        "current_task":"当前任务是查询订单"
    },
    config = config2,
    context = context
)

for msg in result1["messages"]:
    print(type(msg))
    print(msg.content)
    print("========================")



