from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command, RetryPolicy
from langgraph.checkpoint.memory import MemorySaver
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

class MiniEmailState(TypedDict):
    email_content: str
    category: Literal["question","bug","billing"]| None
    search_results: list[str] | None
    ticket_id: str | None
    draft_reply: str | None

llm = init_chat_model(
    model = "deepseek",
    temperature = 0
)

def classify_email(state:MiniEmailState)->Command[Literal["search_docs","create_ticket","draft_reply"]]:
    email = state["email_content"]
    if "密码" in email:
        category = "question"
        goto = "search_docs"
    elif "崩溃" in email or "报错" in email:
        category = "bug"
        goto = "create_ticket"
    elif "收费" in email or "退款" in email:
        category = "billing"
        goto = "draft_reply"
    else:
        category = "question"
        goto = "search_docs"
    
    return Command(
        update ={"category":category},
        goto = goto
    )
    


def search_docs(state:MiniEmailState)->Command[Literal["draft_reply"]]:
    results = [
        "进入设置页面",
        "点击修改密码",
        "输入新密码并确认",
    ]
    return Command(
        update={"search_results": results},
        goto="draft_reply"
    )

def create_ticket(state:MiniEmailState)->Command[Literal["draft_reply"]]:
    ticket_id = "BUG-001"

    return Command(
        update={"ticket_id": ticket_id},
        goto="draft_reply"
    )

def draft_reply(state:MiniEmailState)->Command[Literal["send_reply"]]:
    category = state["category"]

    if category == "question":
        docs = state["search_results"] or []
        reply = "这是关于您问题的帮助信息：\n" + "\n".join(docs)
    elif category == "bug":
        ticket_id = state["ticket_id"] or "BUG-UNKNOWN"
        reply = f"我们已经记录了您的问题，并创建了工单 {ticket_id}。"
    elif category == "billing":
        reply = "我们已经收到您的账单问题，会尽快为您处理。"
    else:
        reply = "我们已经收到您的邮件，会尽快回复您。"

    return Command(
        update={"draft_reply": reply},
        goto="send_reply"
    )

def send_reply(state:MiniEmailState)->dict:
    print("最终回复：")
    print(state["draft_reply"])
    return {}

workflow = StateGraph(MiniEmailState)

workflow.add_node("classify_email", classify_email)
workflow.add_node("search_docs", search_docs)
workflow.add_node("create_ticket", create_ticket)
workflow.add_node("draft_reply", draft_reply)
workflow.add_node("send_reply", send_reply)

workflow.add_edge(START, "classify_email")
workflow.add_edge("send_reply", END)

app = workflow.compile()

initial_state = {
    "email_content": "怎么重置我的密码？",
    "category": None,
    "search_results": None,
    "ticket_id": None,
    "draft_reply": None,
}

app.invoke(initial_state)