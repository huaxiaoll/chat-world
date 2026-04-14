"""
ReAct推理引擎模块 - 核心执行引擎

文件作用：
    实现ReAct（Reasoning + Acting）推理模式。
    通过思考-行动-观察循环，让LLM能够使用工具解决问题。

核心流程：
    1. 接收用户输入
    2. 构建消息（系统提示 + 历史 + 当前输入）
    3. 调用LLM
    4. 判断是否需要工具调用
       - 是 → 执行工具 → 观察结果 → 回到步骤2
       - 否 → 返回最终回答
    5. 达到最大步数则停止

设计模式：
    - 策略模式：不同的执行策略
    - 模板方法模式：定义执行骨架
"""

from typing import List, Dict, Any, Optional, Callable
import json
import logging

from .types import (
    StepResult,
    ExecutionTrace,
    ExecutionStatus,
    LLMResponse,
    ToolCallRequest,
    ReActError
)
from .prompts import PromptBuilder, build_tool_result_message


logger = logging.getLogger(__name__)


class ReActEngine:
    """
    ReAct推理引擎 - 实现思考-行动-观察循环
    
    作用：
        - 协调LLM和工具执行
        - 管理执行状态
        - 记录执行轨迹
    
    使用方式：
        engine = ReActEngine(llm_client, tool_executor, tools)
        result = engine.run("帮我查一下上次聊到吉他的内容")
    
    Attributes:
        llm_client: LLM客户端
        tool_executor: 工具执行器
        tools: 工具定义列表
        max_steps: 最大执行步数
        prompt_builder: 提示词构建器
    """
    
    def __init__(
        self,
        llm_client,
        tool_executor,
        tools: List[Dict[str, Any]],
        max_steps: int = 5,
        on_step: Optional[Callable[[StepResult], None]] = None,
        character_prompt: str = ""
    ):
        """
        初始化ReAct引擎
        
        Args:
            llm_client: LLM客户端实例
            tool_executor: 工具执行器实例
            tools: 工具定义列表（OpenAI格式）
            max_steps: 最大执行步数，防止无限循环
            on_step: 步骤回调函数，用于实时反馈
            character_prompt: 角色人设提示词
        
        Variables:
            prompt_builder: 提示词构建器实例
            _on_step: 步骤回调函数
        """
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.tools = tools
        self.max_steps = max_steps
        self.prompt_builder = PromptBuilder(tools, character_prompt=character_prompt)
        self._on_step = on_step
    
    def run(
        self,
        user_input: str,
        context: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        执行ReAct循环
        
        作用：
            - 接收用户输入
            - 执行思考-行动-观察循环
            - 返回最终回答
        
        Args:
            user_input: 用户输入
            context: 上下文消息列表
            
        Returns:
            最终回答
            
        Raises:
            ReActError: 执行过程中发生错误
        """
        trace = ExecutionTrace(query=user_input)
        messages = self._build_initial_messages(user_input, context)
        
        try:
            for step_num in range(1, self.max_steps + 1):
                step_result = self._execute_step(step_num, messages)
                trace.add_step(step_result)
                
                if self._on_step:
                    self._on_step(step_result)
                
                if step_result.is_final:
                    trace.status = ExecutionStatus.COMPLETED
                    trace.final_answer = step_result.final_answer
                    return step_result.final_answer
                
                if step_result.tool_name:
                    self._add_tool_result_to_messages(
                        messages, 
                        step_result
                    )
            
            trace.status = ExecutionStatus.MAX_STEPS
            return self._handle_max_steps(trace)
            
        except Exception as e:
            trace.status = ExecutionStatus.FAILED
            logger.error(f"ReAct执行失败: {e}")
            raise ReActError(str(e), step=trace.total_steps)
    
    def _build_initial_messages(
        self,
        user_input: str,
        context: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, Any]]:
        """
        构建初始消息列表
        
        作用：组装系统提示、上下文和用户输入
        
        Args:
            user_input: 用户输入
            context: 上下文消息
            
        Returns:
            消息列表
        """
        messages = self.prompt_builder.build_messages(user_input, context)
        return messages
    
    def _execute_step(
        self,
        step_num: int,
        messages: List[Dict[str, Any]]
    ) -> StepResult:
        """
        执行单步
        
        作用：
            - 调用LLM
            - 解析响应
            - 执行工具（如果需要）
        
        Args:
            step_num: 步骤编号
            messages: 当前消息列表
            
        Returns:
            步骤结果
        """
        llm_response = self._call_llm(messages)
        
        if llm_response.has_tool_calls:
            return self._handle_tool_call(step_num, llm_response, messages)
        else:
            return self._handle_final_answer(step_num, llm_response)
    
    def _call_llm(self, messages: List[Dict[str, Any]]) -> LLMResponse:
        """
        调用LLM
        
        作用：
            - 协调API调用和数据解析
            - 不涉及具体解析逻辑（由types.py负责）
        
        Args:
            messages: 消息列表
            
        Returns:
            LLM响应
        
        Variables:
            response: OpenAI原始响应对象
        """
        # 调用原始API
        response = self.llm_client.chat_raw(
            messages=messages,
            tools=self.tools
        )
        
        # 解析逻辑由types.py负责
        return LLMResponse.from_openai_response(response)
    
    def _handle_tool_call(
        self,
        step_num: int,
        llm_response: LLMResponse,
        messages: List[Dict[str, Any]]
    ) -> StepResult:
        """
        处理工具调用
                    
        作用：
            - 执行工具
            - 记录结果
            - 更新消息列表
        
        Args:
            step_num: 步骤编号
            llm_response: LLM响应
            messages: 消息列表
            
        Returns:
            步骤结果
        """
        tool_call = llm_response.tool_calls[0]
        
        arguments_str = json.dumps(tool_call.arguments, ensure_ascii=False)
        
        messages.append({
            "role": "assistant",
            "content": llm_response.content,
            "tool_calls": [{
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.name,
                    "arguments": arguments_str
                }
            }]
        })
        
        tool_result = self.tool_executor.execute(
            tool_call.name,
            tool_call.arguments
        )
        
        observation = self._format_tool_result(tool_result)
        
        return StepResult(
            step=step_num,
            thought=llm_response.content,
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            tool_args=tool_call.arguments,
            tool_result=tool_result.model_dump(),
            observation=observation,
            is_final=False
        )
    
    def _handle_final_answer(
        self,
        step_num: int,
        llm_response: LLMResponse
    ) -> StepResult:
        """
        处理最终回答
        
        作用：LLM决定不再调用工具，直接返回答案
        
        Args:
            step_num: 步骤编号
            llm_response: LLM响应
            
        Returns:
            步骤结果
        """
        return StepResult(
            step=step_num,
            thought=llm_response.content,
            is_final=True,
            final_answer=llm_response.content
        )
    
    def _add_tool_result_to_messages(
        self,
        messages: List[Dict[str, Any]],
        step_result: StepResult
    ) -> None:
        """
        将工具结果添加到消息列表
        
        作用：让LLM看到工具执行结果
        
        Args:
            messages: 消息列表
            step_result: 步骤结果
        """
        tool_message = build_tool_result_message(
            tool_call_id=step_result.tool_call_id or f"call_{step_result.step}",
            tool_name=step_result.tool_name,
            result=step_result.tool_result
        )
        messages.append(tool_message)
    
    def _format_tool_result(self, result) -> str:
        """
        格式化工具结果
        
        Args:
            result: 工具执行结果（ToolResult，Pydantic对象）
            
        Returns:
            格式化的观察文本
        
        Variables:
            data: 工具结果字典
            data_content: 数据内容
        """
        data = result.model_dump()
        
        if data.get("success") and data.get("data"):
            data_content = data["data"]
            if isinstance(data_content, list):
                if len(data_content) == 0:
                    return "未找到相关信息"
                return "\n".join(f"- {item}" for item in data_content)
            return str(data_content)
        elif data.get("error"):
            return f"工具执行失败: {data['error']}"
        else:
            return data.get("message", "工具执行完成")
    
    def _handle_max_steps(self, trace: ExecutionTrace) -> str:
        """
        处理达到最大步数的情况
        
        作用：当达到最大步数时，尝试给出一个合理的回答
        
        Args:
            trace: 执行轨迹
            
        Returns:
            最终回答
        """
        last_step = trace.steps[-1] if trace.steps else None
        if last_step and last_step.observation:
            return f"基于目前的信息：{last_step.observation}"
        return "抱歉，我无法在有限的步骤内完成这个任务。"


class ReActEngineBuilder:
    """
    ReAct引擎构建器 - 简化引擎创建过程
    
    作用：
        - 提供流畅的API创建引擎
        - 支持可选配置
    
    使用方式：
        engine = (ReActEngineBuilder()
            .with_llm_client(client)
            .with_tool_executor(executor)
            .with_tools(tools)
            .with_max_steps(5)
            .build())
    """
    
    def __init__(self):
        """初始化构建器"""
        self._llm_client = None
        self._tool_executor = None
        self._tools = []
        self._max_steps = 5
        self._on_step = None
        self._character_prompt = ""
    
    def with_llm_client(self, llm_client) -> "ReActEngineBuilder":
        """设置LLM客户端"""
        self._llm_client = llm_client
        return self
    
    def with_tool_executor(self, tool_executor) -> "ReActEngineBuilder":
        """设置工具执行器"""
        self._tool_executor = tool_executor
        return self
    
    def with_tools(self, tools: List[Dict[str, Any]]) -> "ReActEngineBuilder":
        """设置工具列表"""
        self._tools = tools
        return self
    
    def with_max_steps(self, max_steps: int) -> "ReActEngineBuilder":
        """设置最大步数"""
        self._max_steps = max_steps
        return self
    
    def with_step_callback(self, callback: Callable[[StepResult], None]) -> "ReActEngineBuilder":
        """设置步骤回调"""
        self._on_step = callback
        return self
    
    def with_character_prompt(self, character_prompt: str) -> "ReActEngineBuilder":
        """设置角色人设提示词"""
        self._character_prompt = character_prompt
        return self
    
    def build(self) -> ReActEngine:
        """
        构建引擎实例
        
        Returns:
            ReActEngine实例
            
        Raises:
            ValueError: 缺少必要配置
        """
        if not self._llm_client:
            raise ValueError("必须设置LLM客户端")
        if not self._tool_executor:
            raise ValueError("必须设置工具执行器")
        
        return ReActEngine(
            llm_client=self._llm_client,
            tool_executor=self._tool_executor,
            tools=self._tools,
            max_steps=self._max_steps,
            on_step=self._on_step,
            character_prompt=self._character_prompt
        )
