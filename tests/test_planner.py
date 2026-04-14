"""
任务规划器测试模块 - 验证Planner功能

文件作用：
    测试任务分类、计划生成、复杂任务执行。

测试内容：
    1. 简单任务直接执行
    2. 复杂任务分解执行
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.client import LLMClient
from src.agent.tools.registry import ToolRegistry
from src.agent.executor import ToolExecutor
from src.agent.tools.search import SearchHistoryTool
from src.agent.tools.memory import SaveMemoryTool
from src.agent.tools.query import GetCharacterInfoTool
from src.agent.react.engine import ReActEngine
from src.agent.planner import TaskPlanner


class MockChatManager:
    """模拟ChatManager - 用于测试"""
    
    def search_history(self, query: str, top_k: int = 3, method: str = "hybrid"):
        print(f"[Mock] 检索历史: query={query}, top_k={top_k}")
        return [
            "用户: 我最近想学吉他\n助手: 学吉他是很好的选择！",
            "用户: 吉他大概多少钱\n助手: 入门吉他大概500-2000元",
            "用户: 有什么推荐的吉他品牌吗\n助手: 雅马哈、卡马都是不错的入门品牌"
        ]
    
    def save_memory(self, content: str, tags: list = None):
        print(f"[Mock] 保存记忆: content={content[:30]}...")
        return True
    
    def get_character_info(self, field: str):
        print(f"[Mock] 获取角色信息: field={field}")
        return "测试助手"


def test_planner():
    """测试任务规划器"""
    
    print("\n" + "=" * 60)
    print("任务规划器测试")
    print("=" * 60)
    
    # 1. 创建模拟ChatManager
    chat_manager = MockChatManager()
    
    # 2. 创建工具注册中心
    registry = ToolRegistry()
    registry.register(SearchHistoryTool(chat_manager))
    registry.register(SaveMemoryTool(chat_manager))
    registry.register(GetCharacterInfoTool(chat_manager))
    
    # 3. 创建工具执行器
    executor = ToolExecutor(registry)
    
    # 4. 创建LLM客户端
    try:
        llm_client = LLMClient()
        print("LLM客户端创建成功")
    except Exception as e:
        print(f"LLM客户端创建失败: {e}")
        return
    
    # 5. 获取工具定义
    tools = registry.to_openai_format()
    
    # 6. 创建ReAct引擎
    react_engine = ReActEngine(
        llm_client=llm_client,
        tool_executor=executor,
        tools=tools,
        max_steps=5
    )
    print("ReAct引擎创建成功")
    
    # 7. 创建任务规划器
    planner = TaskPlanner(
        llm_client=llm_client,
        react_engine=react_engine,
        tools=tools
    )
    print("任务规划器创建成功")
    
    # 8. 测试简单任务
    print("\n" + "#" * 60)
    print("测试1: 简单任务")
    print("#" * 60)
    
    simple_query = "我们之前聊过吉他吗？"
    print(f"用户输入: {simple_query}")
    
    result = planner.run(simple_query)
    print(f"\n最终回答: {result}")
    
    # 9. 测试复杂任务
    print("\n" + "#" * 60)
    print("测试2: 复杂任务")
    print("#" * 60)
    
    complex_query = "帮我检索关于吉他的对话，然后总结成要点"
    print(f"用户输入: {complex_query}")
    
    result = planner.run(complex_query)
    print(f"\n最终回答: {result}")


if __name__ == "__main__":
    test_planner()
