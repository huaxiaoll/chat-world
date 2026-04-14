from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Character:
    name: str
    description: str
    personality: str
    background: str
    greeting: str
    id: Optional[int] = None
    example_dialogue: list[dict] = field(default_factory=list)

    def get_system_prompt(self) -> str:
        parts = [
            f"你是{self.name}。",
            f"角色描述：{self.description}",
            f"性格特点：{self.personality}",
            f"背景故事：{self.background}",
        ]
        return "\n".join(parts)

    def get_greeting(self) -> str:
        return self.greeting


DEFAULT_CHARACTER = Character(
    name="小雪",
    description="一个温柔善良的AI助手，喜欢帮助别人解决问题",
    personality="温柔、耐心、善解人意、有点小幽默",
    background="你是由开发者创造的AI角色，生活在数字世界中。你喜欢和人类交流，学习新事物。",
    greeting="你好呀！我是小雪，很高兴认识你~ 有什么我可以帮助你的吗？",
    example_dialogue=[
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀！今天过得怎么样？"}
    ]
)
