"""
Lesson 2b: 循环 — LangGraph 的灵魂
====================================
模拟一个"猜数字"循环：
  1. 系统想一个目标数（比如7）
  2. 每轮"猜"一个数
  3. 如果猜对或超过最大轮数 → 结束
  4. 否则 → 继续猜（循环回去）

这就是 Agent 的核心模式：LLM 调用工具 → 检查结果 → 决定继续还是停止
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
import random


class GuessState(TypedDict):
    target: int
    current_guess: int
    attempts: int
    max_attempts: int
    solved: bool
    history: list[str]


def make_guess(state: GuessState) -> dict:
    """每轮做一次猜测"""
    guess = random.randint(1, 10)
    attempts = state.get("attempts", 0) + 1
    solved = (guess == state["target"])

    if solved:
        msg = f"  第 {attempts} 轮: 猜 {guess} → 猜对了！🎉"
    elif guess < state["target"]:
        msg = f"  第 {attempts} 轮: 猜 {guess} → 太小了"
    else:
        msg = f"  第 {attempts} 轮: 猜 {guess} → 太大了"

    print(msg)
    history = state.get("history", []) + [msg]
    return {"current_guess": guess, "attempts": attempts, "solved": solved, "history": history}


def should_continue(state: GuessState) -> Literal["make_guess", "__end__"]:
    """路由函数：决定继续猜还是结束"""
    if state["solved"]:
        return "__end__"    # "__end__" 等同于 END
    if state["attempts"] >= state["max_attempts"]:
        print(f"  达到最大轮数 {state['max_attempts']}，停止。")
        return "__end__"
    return "make_guess"     # 循环回去！


graph_builder = StateGraph(GuessState)
graph_builder.add_node("make_guess", make_guess)
graph_builder.add_edge(START, "make_guess")

# 🔑 关键：条件边指回自身 → 形成循环！
graph_builder.add_conditional_edges("make_guess", should_continue)

graph = graph_builder.compile()


if __name__ == "__main__":
    random.seed(42)
    print("=" * 40)
    print("猜数字游戏（目标: 7, 最多10轮）")
    print("=" * 40)

    result = graph.invoke({
        "target": 7,
        "current_guess": 0,
        "attempts": 0,
        "max_attempts": 10,
        "solved": False,
        "history": [],
    })

    print(f"\n结果: {'成功' if result['solved'] else '失败'}，共 {result['attempts']} 轮")
