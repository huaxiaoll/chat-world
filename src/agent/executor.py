"""
工具执行器模块 - 负责工具的执行和错误处理

文件作用：
    提供工具执行的统一入口，处理超时、错误和日志。
    是Agent系统调用工具的核心组件。

设计模式：
    - 外观模式：简化工具调用的复杂性
    - 责任链模式：验证 → 执行 → 结果处理

核心功能：
    - execute(): 执行工具
    - execute_with_timeout(): 带超时的执行
    - batch_execute(): 批量执行
"""

import json
import logging
from typing import Dict, Any, Optional, List
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from .tools.base import Tool, ToolResult
from .tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    工具执行器 - 负责工具的执行和错误处理
    
    作用：
        - 提供统一的工具执行入口
        - 处理超时和异常
        - 记录执行日志
    
    使用方式：
        executor = ToolExecutor(registry)
        result = executor.execute("search_history", {"query": "吉他"})
    
    Attributes:
        registry: 工具注册中心
        default_timeout: 默认超时时间（秒）
    """
    
    def __init__(
        self,
        registry: ToolRegistry,
        default_timeout: int = 30
    ):
        """
        初始化工具执行器
        
        Args:
            registry: 工具注册中心实例
            default_timeout: 默认超时时间（秒）
        
        Variables:
            _thread_pool: 线程池，用于超时控制
        """
        self.registry = registry
        self.default_timeout = default_timeout
        self._thread_pool = ThreadPoolExecutor(max_workers=4)
    
    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        timeout: Optional[int] = None
    ) -> ToolResult:
        """
        执行指定工具
        
        作用：查找并执行工具，处理异常和超时
        
        Args:
            tool_name: 工具名称
            args: 工具参数
            timeout: 超时时间（秒），None使用工具默认超时
            
        Returns:
            执行结果
        """
        tool = self.registry.get(tool_name)
        if tool is None:
            return ToolResult(
                success=False,
                error=f"工具不存在: {tool_name}",
                message="请检查工具名称是否正确"
            )
        
        actual_timeout = timeout or tool.timeout or self.default_timeout
        
        try:
            result = self._execute_with_timeout(tool, args, actual_timeout)
            logger.info(f"工具执行成功: {tool_name}")
            return result
        except FuturesTimeoutError:
            logger.warning(f"工具执行超时: {tool_name} ({actual_timeout}s)")
            return ToolResult(
                success=False,
                error=f"工具执行超时 ({actual_timeout}秒)",
                message=f"工具 {tool_name} 执行时间过长"
            )
        except Exception as e:
            logger.error(f"工具执行异常: {tool_name}, 错误: {e}")
            return ToolResult(
                success=False,
                error=str(e),
                message=f"工具 {tool_name} 执行失败"
            )
    
    def _execute_with_timeout(
        self,
        tool: Tool,
        args: Dict[str, Any],
        timeout: int
    ) -> ToolResult:
        """
        带超时控制的工具执行
        
        作用：使用线程池实现超时控制
        
        Args:
            tool: 工具实例
            args: 工具参数
            timeout: 超时时间
            
        Returns:
            执行结果
            
        Raises:
            TimeoutError: 执行超时
        """
        future = self._thread_pool.submit(tool.run, args)
        return future.result(timeout=timeout)
    
    def execute_from_llm_output(
        self,
        tool_call: Dict[str, Any]
    ) -> ToolResult:
        """
        从LLM输出执行工具
        
        作用：解析LLM的tool_call格式并执行
        
        Args:
            tool_call: LLM返回的工具调用格式
                {
                    "id": "call_xxx",
                    "function": {
                        "name": "search_history",
                        "arguments": "{\"query\": \"吉他\"}"
                    }
                }
            
        Returns:
            执行结果
        """
        try:
            function_info = tool_call.get("function", {})
            tool_name = function_info.get("name")
            arguments_str = function_info.get("arguments", "{}")
            
            args = json.loads(arguments_str)
            
            return self.execute(tool_name, args)
            
        except json.JSONDecodeError as e:
            return ToolResult(
                success=False,
                error=f"参数解析失败: {e}",
                message="LLM返回的参数格式错误"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="工具调用解析失败"
            )
    
    def batch_execute(
        self,
        tool_calls: List[Dict[str, Any]]
    ) -> List[ToolResult]:
        """
        批量执行工具
        
        作用：并行执行多个工具调用
        
        Args:
            tool_calls: 工具调用列表
            
        Returns:
            执行结果列表（顺序对应）
        """
        futures = []
        for tool_call in tool_calls:
            future = self._thread_pool.submit(
                self.execute_from_llm_output,
                tool_call
            )
            futures.append(future)
        
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as e:
                results.append(ToolResult(
                    success=False,
                    error=str(e),
                    message="批量执行失败"
                ))
        
        return results
    
    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        获取可用工具列表（OpenAI格式）
        
        Returns:
            工具描述列表
        """
        return self.registry.to_openai_format()
    
    def get_tool_names(self) -> List[str]:
        """
        获取所有工具名称
        
        Returns:
            工具名称列表
        """
        return self.registry.list_names()
    
    def shutdown(self) -> None:
        """
        关闭执行器
        
        作用：释放线程池资源
        """
        self._thread_pool.shutdown(wait=False)
    
    def __repr__(self) -> str:
        return f"<ToolExecutor: {len(self.registry)} tools available>"
