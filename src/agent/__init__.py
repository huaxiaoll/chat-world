"""
Agent系统模块

模块作用：
    提供完整的Agent能力，包括工具系统、推理引擎和任务规划。

子模块：
    - interfaces: 接口定义
    - tools: 工具系统
    - executor: 工具执行器
    - react: ReAct推理引擎

使用方式：
    from src.agent import ToolRegistry, ToolExecutor, ReActEngine
    from src.agent.interfaces import IRetrievalCapability
"""

from .interfaces import (
    IRetrievalCapability,
    IMemoryCapability,
    ICharacterCapability,
    IToolExecutorCapability
)
from .executor import ToolExecutor
from .tools import (
    Tool,
    ToolInput,
    ToolResult,
    ToolCategory,
    ToolRegistry,
    ToolRegistrySingleton,
    SearchHistoryTool,
    SaveMemoryTool,
    GetCharacterInfoTool
)
from .react import (
    ReActEngine,
    ReActEngineBuilder,
    StepResult,
    ExecutionTrace,
    ExecutionStatus,
    ReActError
)

__all__ = [
    # 接口
    'IRetrievalCapability',
    'IMemoryCapability',
    'ICharacterCapability',
    'IToolExecutorCapability',
    # 执行器
    'ToolExecutor',
    # 工具基类
    'Tool',
    'ToolInput',
    'ToolResult',
    'ToolCategory',
    # 注册中心
    'ToolRegistry',
    'ToolRegistrySingleton',
    # 具体工具
    'SearchHistoryTool',
    'SaveMemoryTool',
    'GetCharacterInfoTool',
    # ReAct引擎
    'ReActEngine',
    'ReActEngineBuilder',
    'StepResult',
    'ExecutionTrace',
    'ExecutionStatus',
    'ReActError',
]
