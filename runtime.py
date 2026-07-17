from langchain.tools import ToolRuntime,tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent


model = init_chat_model(
    model = "deepseek-chat",
    model_provider="deepseek",
    temperature = 0.7
)

@tool
def debug_runtime(runtime:ToolRuntime):
    """查看当前Agent运行环境。
    当用户询问当前状态、运行信息、上下文信息时调用。"""
    print(runtime)

    print(dir(runtime))

    return "ok"

agent = create_agent(
    model=model,
    tools=[debug_runtime],
    system_prompt="你是一个帮助用户调试的助手。"
)

result = agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"查看运行环境"
            }
        ]
    }
)

print(result.content)

