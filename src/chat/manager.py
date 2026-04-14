"""
聊天管理器模块 - 管理对话流程、消息存储和向量检索

文件作用：
    本模块是聊天系统的核心控制器，负责：
    1. 管理对话流程（用户消息 → LLM回复 → 存储）
    2. 消息持久化（MySQL/JSON存储）
    3. RAG检索（向量检索 + BM25 + 混合检索）

企业级RAG存储策略：
    1. 存储完整对话轮次（用户问题 + 助手回复）
    2. 每个文档包含丰富元数据（时间戳、轮次、角色等）
    3. 文档ID规范化：chat_{session_id}_round_{n:03d}
    4. 支持元数据过滤检索（V3功能）
"""

import json
import os
import uuid
from datetime import datetime
from typing import Optional, List
from character.character import Character
from storage.base import StorageBackend, Message
from vector.embedding import EmbeddingService
from vector.store import VectorStore, Document


def load_player_config() -> dict:
    """
    加载玩家配置 - 从JSON文件读取玩家名称和背景信息
    
    Variables:
        config_path: 玩家配置文件的绝对路径
    """
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "player_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"name": "玩家", "description": "", "background": ""}


class ChatManager:
    """
    聊天管理器 - 管理对话流程、消息存储和向量检索
    
    企业级RAG存储策略：
        1. 存储完整对话轮次（用户问题 + 助手回复）
        2. 每个文档包含丰富元数据（时间戳、轮次、角色等）
        3. 文档ID规范化：chat_{session_id}_round_{n:03d}
        4. 支持元数据过滤检索（V3功能）
    """
    
    def __init__(
        self,
        character: Character,
        character_id: int,
        player_name: Optional[str] = None,
        player_id: Optional[int] = None,
        storage: Optional[StorageBackend] = None,
        session_id: Optional[str] = None,
        max_history: int = 20,
        enable_vector: bool = True,
        enable_rerank: bool = True
    ):
        """
        初始化聊天管理器
        
        Args:
            character: 角色对象
            character_id: 角色ID
            player_name: 玩家名称（可选，默认从配置读取）
            player_id: 玩家ID（可选）
            storage: 存储后端（可选）
            session_id: 会话ID（可选）
            max_history: 最大历史消息数
            enable_vector: 是否启用向量检索
            enable_rerank: 是否启用重排序功能（V2）
        
        Variables:
            player_config: 从JSON文件加载的玩家配置字典
            embedding_service: 文本嵌入服务实例
            vector_dir: 向量存储持久化目录路径
        """
        self.character = character
        self.character_id = character_id
        
        player_config = load_player_config()
        self.player_name = player_name if player_name else player_config.get("name", "玩家")
        self.player_id = player_id
        
        self.max_history = max_history
        self.storage = storage
        self.session_id = session_id
        self.messages: List[Message] = []
        
        # RAG存储策略相关属性
        self.current_round: int = 0  # 当前对话轮次计数器
        self.pending_user_message: Optional[dict] = None  # 暂存用户消息，等待助手回复后合并存储
        
        self.enable_vector = enable_vector
        self.enable_rerank = enable_rerank
        self.vector_store: Optional[VectorStore] = None
        
        if self.enable_vector:
            try:
                embedding_service = EmbeddingService(backend="openai")
                vector_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "vector_store")
                self.vector_store = VectorStore(
                    embedding_service, 
                    persist_dir=vector_dir,
                    enable_rerank=enable_rerank
                )
            except Exception as e:
                print(f"向量存储初始化失败: {e}")
                self.vector_store = None
        
        if self.storage and self.session_id:
            self.messages = self.storage.load_messages(self.session_id)
            # 从已有消息中计算当前轮次
            self._recalculate_round()
    
    def _recalculate_round(self):
        """
        重新计算当前对话轮次
        
        作用：从已有消息中计算当前轮次，用于加载历史会话时恢复状态
        
        Variables:
            user_msg_count: 用户消息数量，用于计算当前轮次
        """
        user_msg_count = sum(1 for msg in self.messages if msg.role == "user")
        self.current_round = user_msg_count

    def start_conversation(self) -> str:
        """
        开始新对话 - 清空历史消息，返回角色问候语
        
        Returns:
            角色的问候语
        
        Variables:
            greeting: 角色的问候语文本
        """
        self.messages = []
        self.current_round = 0
        self.pending_user_message = None
        greeting = self.character.get_greeting()
        self.add_message(greeting, role="assistant")
        return greeting

    def add_message(
        self,
        content: str,
        role: str,
        character_id: Optional[int] = None,
        character_name: Optional[str] = None
    ):
        """
        添加消息到对话历史
        
        企业级RAG存储策略：
            - 用户消息：暂存，等待助手回复后合并存储
            - 助手消息：与暂存的用户消息合并，作为完整对话轮次存入向量库
        
        Args:
            content: 消息内容
            role: 角色（user/assistant）
            character_id: 角色ID（可选）
            character_name: 角色名称（可选）
        
        Variables:
            msg: 消息对象，包含角色、内容、角色ID和角色名称
        """
        # 确定角色信息
        if role == "user":
            character_id = self.player_id if character_id is None else character_id
            character_name = self.player_name if character_name is None else character_name
        elif role == "assistant":
            character_id = self.character_id if character_id is None else character_id
            character_name = self.character.name if character_name is None else character_name
        
        # 添加到消息列表
        msg = Message(
            role=role,
            content=content,
            character_id=character_id,
            character_name=character_name
        )
        self.messages.append(msg)
        self._save_messages()
        
        print(f"[DEBUG] add_message called: role={role}, round={self.current_round}")
        
        # RAG存储策略：按对话轮次存储
        if self.vector_store is not None:
            if role == "user":
                # 用户消息：暂存，等待助手回复
                self.pending_user_message = {
                    "content": content,
                    "character_id": character_id,
                    "character_name": character_name,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                print(f"[DEBUG] 用户消息已暂存，等待助手回复")
            
            elif role == "assistant":
                # 助手消息：与暂存的用户消息合并存储
                if self.pending_user_message:
                    self._store_conversation_round(
                        user_msg=self.pending_user_message,
                        assistant_msg={
                            "content": content,
                            "character_id": character_id,
                            "character_name": character_name
                        }
                    )
                    self.pending_user_message = None
                else:
                    # 没有暂存的用户消息（如问候语），跳过存储
                    print(f"[DEBUG] 无暂存用户消息，跳过向量存储")

    def _store_conversation_round(
        self,
        user_msg: dict,
        assistant_msg: dict
    ):
        """
        存储完整对话轮次到向量库
        
        作用：将用户问题 + 助手回复合并为一个文档存入向量库
        优势：检索时能获取完整上下文（有问有答）
        
        文档格式：
            id: chat_{session_id}_round_{n:03d}
            content: 用户: xxx\n助手: xxx
            metadata: {
                "session_id": "xxx",
                "round": 3,
                "timestamp": "2024-01-15 10:30:00",
                "user_query": "xxx",
                "assistant_reply": "xxx",
                "character_id": 1,
                "character_name": "小雪"
            }
        
        Args:
            user_msg: 用户消息字典
            assistant_msg: 助手消息字典
        
        Variables:
            doc_id: 规范化的文档ID，格式为chat_{session_id}_round_{n:03d}
            user_name: 玩家名称，从用户消息中获取
            assistant_name: 助手角色名称，从助手消息中获取
            doc_content: 合并后的文档内容，包含用户问题和助手回复
            metadata: 文档元数据字典，包含会话ID、轮次、时间戳等信息
            doc: 文档对象，用于存入向量库
        """
        self.current_round += 1
        
        # 生成规范化文档ID：chat_{session_id}_round_{n:03d}
        doc_id = f"chat_{self.session_id}_round_{self.current_round:03d}"
        
        # 合并用户问题和助手回复作为文档内容（使用实际角色名称）
        user_name = user_msg.get('character_name', '玩家')
        assistant_name = assistant_msg.get('character_name', '助手')
        doc_content = f"{user_name}: {user_msg['content']}\n{assistant_name}: {assistant_msg['content']}"
        
        # 构建丰富元数据（支持V3元数据过滤）
        metadata = {
            "session_id": self.session_id,           # 会话ID，支持按会话过滤
            "round": self.current_round,             # 对话轮次，支持按轮次过滤
            "timestamp": user_msg["timestamp"],      # 时间戳，支持按时间过滤
            "user_query": user_msg["content"],       # 用户问题原文
            "assistant_reply": assistant_msg["content"],  # 助手回复原文
            "character_id": assistant_msg["character_id"],  # 角色ID
            "character_name": assistant_msg["character_name"]  # 角色名称
        }
        
        # 创建文档并存入向量库
        doc = Document(
            id=doc_id,
            content=doc_content,
            metadata=metadata
        )
        
        print(f"[DEBUG] 存储对话轮次到向量库: round={self.current_round}")
        print(f"[DEBUG] 文档ID: {doc_id}")
        print(f"[DEBUG] 文档内容: {doc_content[:50]}...")
        
        self.vector_store.add_document(doc)
        print(f"[DEBUG] 对话轮次已存储到向量库")

    def add_user_message(self, content: str):
        """添加用户消息的便捷方法"""
        self.add_message(content, role="user")

    def add_assistant_message(self, content: str):
        """添加助手消息的便捷方法"""
        self.add_message(content, role="assistant")

    def get_relevant_history(
        self, 
        query: str, 
        top_k: int = 3,
        method: str = "hybrid",
        enable_rerank: bool = None
    ) -> List[str]:
        """
        获取相关历史对话 - 支持多种检索方式
        
        作用：RAG检索入口，根据用户Query检索相关历史消息
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            method: 检索方式
                - "vector": 向量语义检索
                - "bm25": BM25关键词检索
                - "hybrid": 混合检索（向量+BM25，RRF融合，推荐）
            enable_rerank: 是否启用Cross-Encoder重排序（仅method="hybrid"时生效）
                - None: 使用初始化时的enable_rerank设置
                - True: 启用重排序（需初始化时enable_rerank=True）
                - False: 仅使用RRF融合，不重排序
            
        Returns:
            相关历史消息列表
        
        Variables:
            results: 检索结果列表，包含SearchResult对象
            threshold: 相似度阈值，用于过滤低分结果
        """
        if self.vector_store is None:
            return []
        
        # 根据method选择检索方式
        if method == "vector":
            # 向量检索：语义相似度匹配
            results = self.vector_store.search(query, top_k=top_k)
        elif method == "bm25":
            # BM25检索：关键词匹配
            results = self.vector_store.search_bm25(query, top_k=top_k)
        else:
            # 混合检索：向量+BM25 + RRF融合 + 可选重排序
            results = self.vector_store.search_hybrid(
                query, 
                top_k=top_k,
                enable_rerank=enable_rerank
            )
        
        # 向量检索分数>0.5，其他检索方式分数>0.01
        threshold = 0.5 if method == "vector" else 0.01
        return [r.document.content for r in results if r.score > threshold]

    def get_messages_for_api(
        self, 
        include_relevant: bool = True,
        retrieval_method: str = "hybrid",
        enable_rerank: bool = None
    ) -> List[dict]:
        """
        获取用于API调用的消息列表 - 包含系统提示、相关历史和当前对话
        
        作用：组装LLM API所需的完整上下文，包括系统提示、检索到的相关历史和当前对话
        
        Args:
            include_relevant: 是否包含向量检索的相关历史
            retrieval_method: 检索方式（vector/bm25/hybrid）
            enable_rerank: 是否启用重排序（仅retrieval_method="hybrid"时生效）
            
        Returns:
            格式化的消息列表，可直接发送给LLM API
        
        Variables:
            api_messages: 格式化的消息列表，用于发送给LLM API
            last_user_msg: 最后一条用户消息内容，用于检索相关历史
            relevant: 检索到的相关历史消息列表
            context: 格式化的上下文字符串，包含相关历史对话
            recent_messages: 最近的N条消息列表
        """
        api_messages = [
            {"role": "system", "content": self.character.get_system_prompt()}
        ]
        
        if include_relevant and self.vector_store is not None and self.messages:
            last_user_msg = None
            for msg in reversed(self.messages):
                if msg.role == "user":
                    last_user_msg = msg.content
                    break
            
            if last_user_msg:
                relevant = self.get_relevant_history(
                    last_user_msg, 
                    top_k=3,
                    method=retrieval_method,
                    enable_rerank=enable_rerank
                )
                if relevant:
                    context = "以下是相关的历史对话：\n" + "\n".join(relevant)
                    api_messages.append({"role": "system", "content": context})
        
        recent_messages = self.messages[-self.max_history:]
        for msg in recent_messages:
            api_messages.append({"role": msg.role, "content": msg.content})
        
        return api_messages

    def get_history_display(self) -> str:
        """
        获取用于显示的对话历史 - 格式化为可读字符串
        
        Returns:
            格式化的对话历史字符串
        
        Variables:
            lines: 格式化后的对话行列表
            char_name: 角色名称
            player_name: 玩家名称
        """
        if not self.messages:
            return "暂无对话记录"
        lines = []
        for msg in self.messages:
            if msg.role == "assistant":
                char_name = msg.character_name or self.character.name
                lines.append(f"🤖 {char_name}: {msg.content}")
            else:
                player_name = msg.character_name or self.player_name
                lines.append(f"👤 {player_name}: {msg.content}")
        return "\n".join(lines)

    def _save_messages(self):
        """保存消息到存储后端"""
        if self.storage and self.session_id:
            self.storage.save_messages(self.session_id, self.messages)

    def load_from_storage(self):
        """从存储后端加载消息"""
        if self.storage and self.session_id:
            self.messages = self.storage.load_messages(self.session_id)
    
    def get_all_messages(self) -> List[Message]:
        """获取所有消息列表"""
        return self.messages
    
    # ========== Agent工具系统接口实现 ==========
    
    def mark_important(
        self,
        round_num: int,
        tags: List[str],
        importance: int = 3
    ) -> bool:
        """
        标记某轮对话为重要记忆 - 实现IMemoryCapability接口
        
        作用：
            - 给指定轮次的对话打标签
            - 设置重要性等级
            - 后续检索时按重要性加权
        
        Args:
            round_num: 对话轮次（-1表示当前轮次）
            tags: 标签列表（如 ["重要", "吉他"]）
            importance: 重要性等级 1-5（0表示取消标记）
            
        Returns:
            是否标记成功
        
        Variables:
            actual_round: 实际要标记的轮次
            doc_id: 文档ID，格式为chat_{session_id}_round_{n:03d}
            metadata: 更新后的元数据字典
        """
        #是否开启向量存储
        if self.vector_store is None:
            return False
        
        # 确定要标记的轮次
        actual_round = round_num if round_num > 0 else self.current_round
        doc_id = f"chat_{self.session_id}_round_{actual_round:03d}"
        
        # 更新向量库中的文档元数据
        try:
            # 获取现有文档
            doc = self.vector_store.get_document_by_id(doc_id)
            if doc is None:
                return False
            
            # 更新元数据
            metadata = doc.metadata.copy()
            metadata["tags"] = tags
            metadata["importance"] = importance
            
            # 创建更新后的文档
            updated_doc = Document(
                id=doc_id,
                content=doc.content,
                metadata=metadata
            )
            
            # 更新向量库
            self.vector_store.update_document(updated_doc)
            return True
            
        except Exception as e:
            print(f"标记重要记忆失败: {e}")
            return False
    
    def get_memory_weight(self, importance: int) -> float:
        """
        根据重要性计算检索权重 - 实现IMemoryCapability接口
        
        作用：返回固定的记忆权重倍数
        
        Args:
            importance: 重要性等级 1-5
            
        Returns:
            检索分数权重（固定1.5）
        """
        return 1.5
    
    def get_character_info(self, field: str) -> Optional[str]:
        """
        获取角色信息 - 实现ICharacterCapability接口
        
        作用：根据字段名获取角色属性
        
        Args:
            field: 字段名（name/personality/background/greeting/system_prompt）
            
        Returns:
            字段值，不存在则返回None
        """
        field_mapping = {
            "name": self.character.name,
            "personality": self.character.personality,
            "background": self.character.background,
            "greeting": self.character.greeting,
            "system_prompt": self.character.get_system_prompt()
        }
        return field_mapping.get(field)
    
    @property
    def character_name(self) -> str:
        """
        获取角色名称 - 实现ICharacterCapability接口
        
        Returns:
            角色名称
        """
        return self.character.name
    
    def setup_tools(self) -> 'ToolRegistry':
        """
        设置工具系统 - 创建并注册所有可用工具
        
        作用：
            - 创建工具注册中心
            - 注册检索、记忆、查询工具
            - 返回注册中心供Agent使用
        
        Returns:
            工具注册中心实例
        
        Variables:
            registry: 工具注册中心实例
        """
        from agent.tools import (
            ToolRegistry,
            SearchHistoryTool, SearchMemoryTool,
            SaveMemoryTool, ForgetMemoryTool,
            GetCharacterInfoTool, GetCharacterNameTool
        )
        
        registry = ToolRegistry()
        
        registry.register(SearchHistoryTool(self))
        registry.register(SearchMemoryTool(self))
        registry.register(SaveMemoryTool(self))
        registry.register(ForgetMemoryTool(self))
        registry.register(GetCharacterInfoTool(self))
        registry.register(GetCharacterNameTool(self))
        
        return registry
