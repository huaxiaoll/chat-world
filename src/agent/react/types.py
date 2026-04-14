"""
ReAct类型定义模块 - 定义推理引擎所需的类型

文件作用：
    定义ReAct推理引擎执行过程中的数据结构。
    包括单步结果、执行状态、错误类型等。

核心类型：
    - StepResult: 单步执行结果
    - ExecutionState: 执行状态
    - ReActError: 错误类型
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class ExecutionStatus(Enum):
    """
    执行状态枚举 - 表示ReAct循环的当前状态
    
    状态流转：
        RUNNING → TOOL_CALL → COMPLETED / FAILED / MAX_STEPS
    """
    RUNNING = "running"          # 正在执行中
    TOOL_CALL = "tool_call"      # 需要调用工具
    COMPLETED = "completed"      # 执行完成
    FAILED = "failed"            # 执行失败
    MAX_STEPS = "max_steps"      # 达到最大步数


class StepResult(BaseModel):
    """
    单步执行结果 - 记录ReAct循环中每一步的执行信息
    
    作用：
        - 记录思考过程
        - 记录工具调用
        - 记录观察结果
        - 用于调试和日志
    
    Attributes:
        step: 步骤编号（从1开始）
        thought: LLM的思考内容
        tool_name: 要调用的工具名称
        tool_args: 工具参数
        tool_result: 工具执行结果
        observation: 观察结果（格式化后的工具结果）
        is_final: 是否是最终回答
        final_answer: 最终回答内容
    """
    step: int = Field(description="步骤编号，从1开始")
    thought: Optional[str] = Field(default=None, description="LLM的思考内容")
    tool_call_id: Optional[str] = Field(default=None, description="工具调用ID，需与assistant消息中的id一致")
    tool_name: Optional[str] = Field(default=None, description="要调用的工具名称")
    tool_args: Optional[Dict[str, Any]] = Field(default=None, description="工具参数")
    tool_result: Optional[Dict[str, Any]] = Field(default=None, description="工具执行结果")
    observation: Optional[str] = Field(default=None, description="观察结果")
    is_final: bool = Field(default=False, description="是否是最终回答")
    final_answer: Optional[str] = Field(default=None, description="最终回答内容")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            "step": self.step,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result": self.tool_result,
            "observation": self.observation,
            "is_final": self.is_final,
            "final_answer": self.final_answer
        }


class ExecutionTrace(BaseModel):
    """
    执行轨迹 - 记录完整的ReAct执行过程
    
    作用：
        - 记录所有步骤
        - 用于调试和分析
        - 可导出为日志
    
    Attributes:
        query: 用户原始查询
        steps: 执行步骤列表
        status: 最终状态
        total_steps: 总步数
        final_answer: 最终回答
    """
    query: str = Field(description="用户原始查询")
    steps: List[StepResult] = Field(default_factory=list, description="执行步骤列表")
    status: ExecutionStatus = Field(default=ExecutionStatus.RUNNING, description="执行状态")
    total_steps: int = Field(default=0, description="总步数")
    final_answer: Optional[str] = Field(default=None, description="最终回答")
    
    def add_step(self, step: StepResult) -> None:
        """
        添加执行步骤
        
        Args:
            step: 步骤结果
        """
        self.steps.append(step)
        self.total_steps = len(self.steps)
    
    def to_summary(self) -> str:
        """
        生成执行摘要
        
        Returns:
            摘要文本
        """
        lines = [f"查询: {self.query}", f"状态: {self.status.value}", f"步数: {self.total_steps}"]
        
        for step in self.steps:
            if step.tool_name:
                lines.append(f"步骤{step.step}: 调用 {step.tool_name}")
            if step.final_answer:
                lines.append(f"最终回答: {step.final_answer[:100]}...")
        
        return "\n".join(lines)


class ReActError(Exception):
    """
    ReAct执行错误 - 自定义异常类型
    
    作用：
        - 区分不同类型的错误
        - 提供错误上下文
    """
    
    def __init__(self, message: str, step: Optional[int] = None, details: Optional[Dict] = None):
        """
        初始化错误
        
        Args:
            message: 错误信息
            step: 发生错误的步骤
            details: 错误详情
        """
        super().__init__(message)
        self.step = step
        self.details = details or {}


class ToolCallRequest(BaseModel):
    """
    工具调用请求 - LLM请求调用工具的数据结构
    
    作用：
        - 解析LLM的工具调用请求
        - 验证参数
    
    Attributes:
        id: 调用ID
        name: 工具名称
        arguments: 工具参数
    """
    id: str = Field(description="调用ID")
    name: str = Field(description="工具名称")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="工具参数")
    
    @classmethod
    def from_openai_tool_call(cls, tool_call: Dict[str, Any]) -> "ToolCallRequest":
        """
        从OpenAI tool_call格式创建实例
        
        Args:
            tool_call: OpenAI返回的tool_call字典
            
        Returns:
            ToolCallRequest实例
        """
        import json
        function = tool_call.get("function", {})
        arguments_str = function.get("arguments", "{}")
        
        try:
            arguments = json.loads(arguments_str) if isinstance(arguments_str, str) else arguments_str
        except json.JSONDecodeError:
            arguments = {}
        
        return cls(
            id=tool_call.get("id", ""),
            name=function.get("name", ""),
            arguments=arguments
        )


class LLMResponse(BaseModel):
    """
    LLM响应 - 封装LLM的响应数据
    
    作用：
        - 统一LLM响应格式
        - 提取工具调用信息
    
    Attributes:
        content: 文本内容
        tool_calls: 工具调用列表
        finish_reason: 结束原因
    """
    content: Optional[str] = Field(default=None, description="文本内容")
    tool_calls: List[ToolCallRequest] = Field(default_factory=list, description="工具调用列表")
    finish_reason: str = Field(default="stop", description="结束原因")
    
    @property
    def has_tool_calls(self) -> bool:
        """是否包含工具调用"""
        return len(self.tool_calls) > 0
    
    @classmethod
    def from_openai_response(cls, response: Any) -> "LLMResponse":
        """
        从OpenAI原始响应创建实例
        
        作用：
            - 解析OpenAI原始响应对象
            - 封装所有解析逻辑
            - 职责：数据层负责解析
        
        Args:
            response: OpenAI API原始响应对象（非字典）
            
        Returns:
            LLMResponse实例
        
        Variables:
            message: 响应中的消息对象
            tool_calls: 解析后的工具调用列表
        """
        import json
        
        # 获取消息对象
        message = response.choices[0].message
        
        # 解析工具调用
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                args_str = tc.function.arguments
                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    args = {}
                
                tool_calls.append(ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args
                ))
        
        return cls(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=response.choices[0].finish_reason
        )
