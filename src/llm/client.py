"""
LLM客户端模块 - 封装OpenAI API调用

文件作用：
    提供统一的LLM调用接口，采用分层设计：
    - Layer 1: 原始API层 - 返回原始响应，职责单一
    - Layer 2: 便捷方法层 - 提供简化的调用方式

设计原则：
    - 底层API保持原始，不做格式化
    - 便捷方法可选，方便简单场景
    - 调用端可以自己解析原始响应

核心方法：
    - chat_raw(): 原始API调用，返回OpenAI原始响应
    - chat(): 便捷方法，返回文本内容
"""

from typing import List, Dict, Any, Optional, Generator
from openai import OpenAI

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class LLMClient:
    """
    LLM客户端 - 封装OpenAI API调用（分层设计）
    
    分层设计：
        Layer 1: chat_raw() - 原始API层，返回原始响应
        Layer 2: chat() - 便捷方法层，返回简化格式
    
    使用建议：
        - 简单场景：使用 chat() 便捷方法
        - 复杂场景：使用 chat_raw() 自己解析
    
    Attributes:
        client: OpenAI客户端实例
        model: 模型名称
    """
    
    def __init__(self):
        """
        初始化LLM客户端
        
        Variables:
            client: OpenAI客户端实例
            model: 模型名称，从配置读取
        """
        Config.validate()
        self.client = OpenAI(
            api_key=Config.API_KEY,
            base_url=Config.BASE_URL
        )
        self.model = Config.MODEL_NAME

    # ========== Layer 1: 原始API层 ==========
    
    def chat_raw(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
        **kwargs
    ) -> Any:
        """
        原始API调用 - 返回OpenAI原始响应对象
        
        作用：
            - 只负责API调用，不做任何格式化
            - 返回原始数据，调用端自己决定如何解析
            - 职责单一，解耦
        
        Args:
            messages: 消息列表
            tools: 工具定义列表（可选）
            stream: 是否流式输出
            **kwargs: 其他参数（如temperature等）
            
        Returns:
            OpenAI原始响应对象
        
        使用示例：
            # 普通调用
            response = client.chat_raw(messages)
            content = response.choices[0].message.content
            
            # 工具调用
            response = client.chat_raw(messages, tools=tools)
            tool_calls = response.choices[0].message.tool_calls
        """
        params = {
            "model": self.model,
            "messages": messages,
        }
        
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"
        
        if not stream:
            params["extra_body"] = {"enable_thinking": False}
        
        params.update(kwargs)
        
        return self.client.chat.completions.create(**params)

    # ========== Layer 2: 便捷方法层 ==========
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        stream: bool = True
    ) -> str | Generator[str, None, None]:
        """
        普通对话 - 便捷方法
        
        作用：简化调用，直接返回文本内容
        适用：不需要工具调用的简单场景
        
        Args:
            messages: 消息列表
            stream: 是否流式输出
            
        Returns:
            文本内容或流式生成器
        
        使用示例：
            # 同步调用
            text = client.chat(messages, stream=False)
            
            # 流式调用
            for chunk in client.chat(messages, stream=True):
                print(chunk, end="")
        """
        if stream:
            return self._chat_stream(messages)
        return self._chat_sync(messages)

    def _chat_sync(self, messages: List[Dict[str, str]]) -> str:
        """
        同步对话 - 内部方法
        
        Args:
            messages: 消息列表
            
        Returns:
            文本内容
        """
        response = self.chat_raw(messages, stream=False)
        return response.choices[0].message.content

    def _chat_stream(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        """
        流式对话 - 内部方法
        
        Args:
            messages: 消息列表
            
        Yields:
            内容片段
        """
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # ========== 兼容方法（保持向后兼容） ==========
    
    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        支持工具调用的对话 - 兼容方法
        
        作用：
            - 保持向后兼容
            - 内部调用 chat_raw()
            - 返回简化的字典格式
        
        注意：
            - 推荐使用 chat_raw() 自己解析
            - 此方法仅为兼容旧代码保留
        
        Args:
            messages: 消息列表
            tools: 工具定义列表（OpenAI格式）
            stream: 是否流式输出（工具调用时不支持流式）
            
        Returns:
            简化的响应字典：
            - content: 文本内容
            - tool_calls: 工具调用列表
            - finish_reason: 结束原因
        """
        response = self.chat_raw(messages=messages, tools=tools, stream=stream)
        
        message = response.choices[0].message
        
        result = {
            "content": message.content,
            "tool_calls": [],
            "finish_reason": response.choices[0].finish_reason
        }
        
        if message.tool_calls:
            for tool_call in message.tool_calls:
                result["tool_calls"].append({
                    "id": tool_call.id,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                })
        
        return result
