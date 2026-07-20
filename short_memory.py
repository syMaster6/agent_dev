from langchain.agents import create_agent,AgentState
from langgraph.checkpoint.memory import InMemorySaver  # [!code highlight]
from langchain.tools import tool


@tool
def get_user_info(content:str)->str:
    """获得用户信息"""
    return f"用户信息{content}"

class CustomAgentState(AgentState):
    user_id:str
    preference:str

agent = create_agent(
    model = "deepseek-chat",
    tools = [get_user_info],
    state_schema= CustomAgentState,
    checkpointer=InMemorySaver(),  # [!code highlight]
)


config1 = {
    "configurable":{
        "thread_id":"1"
    }
}


result1 = agent.invoke(
    {"messages": [{ "role": "user", "content": "Hi! My name is Bob."},],
     "user_id":"123",
     "preference":"pink",
    },
    config = config1
)
print(result1["messages"][-1].content)


result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "What's my name ?And what's my preference?"}]},
    config = config1
)
print(result2["messages"][-1].content)