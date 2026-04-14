from abc import ABC, abstractmethod
from typing import List, Optional
from openai import OpenAI
from config import Config


class EmbeddingBackend(ABC):
    """嵌入后端抽象基类 - 定义文本转向量的接口"""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """将文本列表转换为向量列表"""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """获取向量维度"""
        pass


class OpenAIEmbedding(EmbeddingBackend):
    """OpenAI兼容嵌入后端 - 使用阿里云百炼 text-embedding-v4 模型"""
    
    SUPPORTED_DIMENSIONS = [2048, 1536, 1024, 768, 512, 256, 128, 64]
    
    def __init__(self, model: str = "text-embedding-v4", dimension: int = 1024):
        """
        初始化嵌入后端
        
        Args:
            model: 模型名称，默认 text-embedding-v4
            dimension: 向量维度，支持 2048/1536/1024/768/512/256/128/64，默认 1024
        """
        if dimension not in self.SUPPORTED_DIMENSIONS:
            raise ValueError(f"不支持的维度 {dimension}，支持的维度: {self.SUPPORTED_DIMENSIONS}")
        
        self.client = OpenAI(
            api_key=Config.API_KEY,
            base_url=Config.BASE_URL
        )
        self.model = model
        self._dimension = dimension
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        调用阿里云百炼 API 将文本列表转换为向量列表
        
        Args:
            texts: 文本列表，最多10条，每条最长8192 Token
            
        Returns:
            向量列表
        """
        if not texts:
            return []
        
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self._dimension,
            encoding_format="float"
        )
        return [item.embedding for item in response.data]
    
    def get_dimension(self) -> int:
        """返回向量维度"""
        return self._dimension


class EmbeddingService:
    """嵌入服务 - 统一的文本嵌入服务入口，支持切换不同后端"""
    
    def __init__(self, backend: str = "openai", dimension: int = 1024):
        """
        初始化嵌入服务
        
        Args:
            backend: 后端类型，默认 openai
            dimension: 向量维度，默认 1024
        """
        self.backend = self._create_backend(backend, dimension)
    
    def _create_backend(self, backend: str, dimension: int) -> EmbeddingBackend:
        """创建嵌入后端实例"""
        if backend == "openai":
            return OpenAIEmbedding(dimension=dimension)
        else:
            raise ValueError(f"不支持的嵌入后端: {backend}")
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """将文本列表转换为向量列表"""
        return self.backend.embed(texts)
    
    def embed_single(self, text: str) -> List[float]:
        """将单个文本转换为向量"""
        embeddings = self.backend.embed([text])
        return embeddings[0] if embeddings else []
    
    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.backend.get_dimension()
