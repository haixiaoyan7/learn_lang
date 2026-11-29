"""
Lesson 5: Human-in-the-Loop + Checkpoint
==========================================
模拟一个"费用报销审批系统"：
  1. 员工提交报销申请
  2. 系统自动审核（金额、类别等）
  3. 如果金额 > 1000 → 暂停！等待经理审批
  4. 经理审批后 → 继续处理

核心新概念：
  - interrupt_before / interrupt_after：在指定节点前/后暂停
  - graph.get_state()：查看暂停时的状态
  - graph.update_state()：人工修改状态后恢复
  - graph.invoke(None, config)：从暂停处继续执行
"""

import operator
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# ============================================================
# 第 1 步：定义 State
# ============================================================

class ExpenseState(TypedDict):
    employee: str
    amount: float
    category: str
    auto_check_result: str     # 自动审核结果
    manager_decision: str      # 经理决定
    final_status: str          # 最终状态
    messages: Annotated[list[str], operator.add]


# ============================================================
# 第 2 步：定义节点
# ============================================================

def auto_review(state: ExpenseState) -> dict:
    """自动审核：检查金额和类别"""
    amount = state["amount"]
    category = state["category"]

    if amount <= 0:
        result = "rejected: 金额无效"
    elif category not in ["差旅", "办公", "餐饮", "培训"]:
        result = "rejected: 类别无效"
    elif amount <= 1000:
        result = "auto_approved"
    else:
        result = "needs_manager_approval"

    msg = f"[自动审核] 金额={amount}, 类别={category} → {result}"
    print(f"  {msg}")
    return {"auto_check_result": result, "messages": [msg]}


def manager_review(state: ExpenseState) -> dict:
    """经理审核节点 — 这个节点会被 interrupt！"""
    decision = state.get("manager_decision", "pending")
    msg = f"[经理审核] 决定: {decision}"
    print(f"  {msg}")
    return {"messages": [msg]}


def process_result(state: ExpenseState) -> dict:
    """处理最终结果"""
    auto_result = state["auto_check_result"]
    manager_decision = state.get("manager_decision", "")

    if auto_result == "auto_approved":
        status = "已批准（自动）"
    elif auto_result.startswith("rejected"):
        status = f"已拒绝 — {auto_result}"
    elif manager_decision == "approved":
        status = "已批准（经理审核）"
    elif manager_decision == "rejected":
        status = "已拒绝（经理审核）"
    else:
        status = "待处理"

    msg = f"[最终结果] {status}"
    print(f"  {msg}")
    return {"final_status": status, "messages": [msg]}


# ============================================================
# 第 3 步：路由函数
# ============================================================

def route_after_auto_review(state: ExpenseState) -> Literal["manager_review", "process_result"]:
    if state["auto_check_result"] == "needs_manager_approval":
        return "manager_review"
    return "process_result"


# ============================================================
# 第 4 步：构建 Graph（带 interrupt）
# ============================================================

graph_builder = StateGraph(ExpenseState)

graph_builder.add_node("auto_review", auto_review)
graph_builder.add_node("manager_review", manager_review)
graph_builder.add_node("process_result", process_result)

graph_builder.add_edge(START, "auto_review")
graph_builder.add_conditional_edges("auto_review", route_after_auto_review)
graph_builder.add_edge("manager_review", "process_result")
graph_builder.add_edge("process_result", END)

memory = MemorySaver()

# 🔑 关键：interrupt_before=["manager_review"]
# 图在进入 manager_review 节点之前会自动暂停！
graph = graph_builder.compile(
    checkpointer=memory,
    interrupt_before=["manager_review"],
)

"""
图的结构：
                         ┌──→ [manager_review] ──→ [process_result] → END
START → [auto_review] ──┤       ⏸️ 暂停！
                         └──→ [process_result] ──→ END
"""


# ============================================================
# 第 5 步：演示完整流程
# ============================================================

if __name__ == "__main__":
    # ==========================================
    # 场景 1：小额报销 → 自动通过
    # ==========================================
    print("=" * 55)
    print("场景 1：小额报销（≤1000，自动通过）")
    print("=" * 55)

    config1 = {"configurable": {"thread_id": "expense-001"}}
    result1 = graph.invoke({
        "employee": "张三",
        "amount": 500,
        "category": "差旅",
        "messages": [],
    }, config=config1)
    print(f"\n  → 最终状态: {result1['final_status']}")

    # ==========================================
    # 场景 2：大额报销 → 需要经理审批
    # ==========================================
    print(f"\n{'='*55}")
    print("场景 2：大额报销（>1000，需要经理审批）")
    print("=" * 55)

    config2 = {"configurable": {"thread_id": "expense-002"}}

    # 第一次 invoke —— 会在 manager_review 前暂停
    print("\n[第一步] 提交报销申请...")
    result2 = graph.invoke({
        "employee": "李四",
        "amount": 5000,
        "category": "培训",
        "messages": [],
    }, config=config2)

    # 检查状态 —— 图已暂停！
    state = graph.get_state(config2)
    print(f"\n  图已暂停！")
    print(f"  下一个节点: {state.next}")
    print(f"  当前自动审核结果: {state.values['auto_check_result']}")

    # 模拟经理审批 —— 更新 state 后继续
    print(f"\n[第二步] 经理审批中...")
    print(f"  经理决定: approved ✅")

    # 🔑 关键：update_state 可以在暂停时修改 state
    graph.update_state(
        config2,
        {"manager_decision": "approved"},
    )

    # 🔑 关键：invoke(None, config) 从暂停处继续执行
    print(f"\n[第三步] 继续执行...")
    result2 = graph.invoke(None, config=config2)
    print(f"\n  → 最终状态: {result2['final_status']}")

    # ==========================================
    # 场景 3：大额报销 → 经理拒绝
    # ==========================================
    print(f"\n{'='*55}")
    print("场景 3：大额报销（>1000，经理拒绝）")
    print("=" * 55)

    config3 = {"configurable": {"thread_id": "expense-003"}}

    print("\n[第一步] 提交报销申请...")
    graph.invoke({
        "employee": "王五",
        "amount": 8000,
        "category": "办公",
        "messages": [],
    }, config=config3)

    state3 = graph.get_state(config3)
    print(f"\n  图已暂停！下一个节点: {state3.next}")

    print(f"\n[第二步] 经理审批中...")
    print(f"  经理决定: rejected ❌")

    graph.update_state(config3, {"manager_decision": "rejected"})

    print(f"\n[第三步] 继续执行...")
    result3 = graph.invoke(None, config=config3)
    print(f"\n  → 最终状态: {result3['final_status']}")

    # ==========================================
    # 总结
    # ==========================================
    print(f"\n{'='*55}")
    print("总结")
    print(f"{'='*55}")
    print("""
    Human-in-the-Loop 三步曲：
    1. compile 时设置 interrupt_before/interrupt_after
    2. 暂停后用 graph.update_state() 注入人工决策
    3. 用 graph.invoke(None, config) 从暂停处恢复执行
    """)
