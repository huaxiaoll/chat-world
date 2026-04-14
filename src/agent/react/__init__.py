"""
ReAct推理引擎模块

模块作用：
    提供ReAct（Reasoning + Acting）推理模式的完整实现。
    让LLM能够通过思考-行动-观察循环使用工具解决问题。

核心组件：
    - ReActEngine: 推理引擎
    - ReActEngineBuilder: 引擎构建器
    - StepResult: 步骤结果
    - ExecutionTrace: 执行轨迹

使用方式：
    from src.agent.react import ReActEngine, ReActEngineBuilder
    
    engine = ReActEngine(llm_client, tool_executor, tools)
    result = engine.run("帮我查一下上次聊到吉他的内容")
"""

from .types import (
    StepResult,
    ExecutionTrace,
    ExecutionStatus,
    ReActError,
    ToolCallRequest,
    LLMResponse
)
from .engine import ReActEngine, ReActEngineBuilder
from .prompts import PromptBuilder, build_tool_descriptions

__all__ = [
    # 引擎
    'ReActEngine',
    'ReActEngineBuilder',
    # 类型
    'StepResult',
    'ExecutionTrace',
    'ExecutionStatus',
    'ReActError',
    'ToolCallRequest',
    'LLMResponse',
    # 提示词
    'PromptBuilder',
    'build_tool_descriptions',
]
