"""
Agent工具系统模块

模块作用：
    提供完整的工具系统实现，包括基类、注册中心和具体工具。

使用方式：
    from src.agent.tools import Tool, ToolRegistry, ToolExecutor
    from src.agent.tools import SearchHistoryTool, SaveMemoryTool
"""

from .base import Tool, ToolInput, ToolResult, ToolCategory
from .registry import ToolRegistry, ToolRegistrySingleton
from .search import SearchHistoryTool, SearchMemoryTool
from .memory import SaveMemoryTool, ForgetMemoryTool
from .query import GetCharacterInfoTool, GetCharacterNameTool

__all__ = [
    # 基类
    'Tool',
    'ToolInput',
    'ToolResult',
    'ToolCategory',
    # 注册中心
    'ToolRegistry',
    'ToolRegistrySingleton',
    # 检索工具
    'SearchHistoryTool',
    'SearchMemoryTool',
    # 记忆工具
    'SaveMemoryTool',
    'ForgetMemoryTool',
    # 查询工具
    'GetCharacterInfoTool',
    'GetCharacterNameTool',
]
