"""
ReAct提示词模板模块 - 定义推理引擎的提示词

文件作用：
    提供ReAct推理引擎所需的系统提示词和模板。
    引导LLM进行思考、决策和工具调用。

设计原则：
    - 清晰的角色定义
    - 明确的工具使用指南
    - 引导思考过程
"""

from typing import List, Dict, Any, Optional


REACT_SYSTEM_PROMPT = """{character_prompt}

## 工具使用能力
你具备以下能力：
1. 思考：分析用户问题，决定下一步行动
2. 工具调用：使用可用工具获取信息或执行操作
3. 回答：基于收集的信息给出最终回答

## 工具使用原则
- 只在必要时调用工具
- 优先使用已有信息回答
- 工具调用后，综合结果给出回答
- 如果工具调用失败，尝试其他方式或直接回答

## 可用工具
{tool_descriptions}

## 回答格式
- 以角色身份直接回答用户问题，不要提及工具调用过程
- 保持角色性格和语气
- 如果无法回答，诚实说明原因
"""


REACT_THINKING_PROMPT = """当前任务：{query}

请思考如何回答这个问题。如果需要更多信息，请调用相应工具。
"""


def build_react_system_prompt(tool_descriptions: str, character_prompt: str = "") -> str:
    """
    构建ReAct系统提示词
    
    作用：将角色人设和工具描述合并到系统提示词
    
    Args:
        tool_descriptions: 工具描述文本
        character_prompt: 角色人设提示词
        
    Returns:
        完整的系统提示词
    """
    if not character_prompt:
        character_prompt = "你是一个智能助手。"
    return REACT_SYSTEM_PROMPT.format(
        character_prompt=character_prompt,
        tool_descriptions=tool_descriptions
    )


def build_tool_descriptions(tools: List[Dict[str, Any]]) -> str:
    """
    构建工具描述文本
    
    作用：将工具列表转换为人类可读的描述
    
    Args:
        tools: 工具列表（OpenAI格式）
        
    Returns:
        工具描述文本
    """
    lines = []
    for tool in tools:
        func = tool.get("function", {})
        name = func.get("name", "unknown")
        desc = func.get("description", "无描述")
        
        lines.append(f"### {name}")
        lines.append(f"{desc}")
        
        params = func.get("parameters", {}).get("properties", {})
        if params:
            lines.append("参数:")
            for param_name, param_info in params.items():
                param_desc = param_info.get("description", "")
                param_type = param_info.get("type", "any")
                lines.append(f"  - {param_name} ({param_type}): {param_desc}")
        lines.append("")
    
    return "\n".join(lines)


def format_observation(tool_name: str, result: Dict[str, Any]) -> str:
    """
    格式化工具执行结果为观察文本
    
    作用：将工具结果转换为LLM可理解的观察文本
    
    Args:
        tool_name: 工具名称
        result: 工具执行结果
        
    Returns:
        格式化的观察文本
    """
    success = result.get("success", False)
    data = result.get("data")
    error = result.get("error")
    message = result.get("message", "")
    
    if success and data:
        if isinstance(data, list):
            if len(data) == 0:
                return f"工具 {tool_name} 执行成功，但未找到相关结果。"
            formatted_data = "\n".join(f"- {item}" for item in data)
            return f"工具 {tool_name} 找到以下信息：\n{formatted_data}"
        elif isinstance(data, dict):
            return f"工具 {tool_name} 返回：{data}"
        else:
            return f"工具 {tool_name} 返回：{data}"
    elif error:
        return f"工具 {tool_name} 执行失败：{error}"
    else:
        return f"工具 {tool_name} 执行完成：{message}"


def build_tool_result_message(tool_call_id: str, tool_name: str, result: Dict[str, Any]) -> Dict[str, str]:
    """
    构建工具结果消息（OpenAI格式）
    
    作用：创建tool message用于喂回LLM
    
    Args:
        tool_call_id: 工具调用ID
        tool_name: 工具名称
        result: 工具执行结果
        
    Returns:
        tool message字典
    """
    import json
    
    observation = format_observation(tool_name, result)
    
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": observation
    }


class PromptBuilder:
    """
    提示词构建器 - 统一管理提示词构建逻辑
    
    作用：
        - 构建系统提示词（角色人设 + 工具描述）
        - 构建用户提示词
        - 管理消息历史
    
    Attributes:
        tool_descriptions: 工具描述文本
        system_prompt: 系统提示词
    """
    
    def __init__(
        self,
        tools: List[Dict[str, Any]],
        character_prompt: str = ""
    ):
        """
        初始化提示词构建器
        
        Args:
            tools: 工具列表（OpenAI格式）
            character_prompt: 角色人设提示词
        """
        self.tool_descriptions = build_tool_descriptions(tools)
        self.system_prompt = build_react_system_prompt(
            self.tool_descriptions,
            character_prompt=character_prompt
        )
    
    def build_messages(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        构建完整的消息列表
        
        作用：组装系统提示、历史消息和当前用户输入
        
        Args:
            user_input: 用户输入
            history: 历史消息列表
            
        Returns:
            完整的消息列表
        """
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": user_input})
        
        return messages
    
    def get_tools_openai_format(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        获取OpenAI格式的工具定义
        
        Args:
            tools: 工具列表
            
        Returns:
            OpenAI格式的工具定义
        """
        return tools
