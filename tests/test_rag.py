"""
RAG混合检索测试脚本

测试内容：
    1. 向量检索（语义匹配）
    2. BM25检索（关键词匹配）
    3. 混合检索（RRF融合）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vector.embedding import EmbeddingService
from src.vector.store import VectorStore, Document


def test_rag_retrieval():
    """测试RAG检索功能"""
    
    print("=" * 60)
    print("  RAG 混合检索测试")
    print("=" * 60)
    
    # 1. 初始化向量存储
    print("\n[1] 初始化向量存储...")
    try:
        embedding_service = EmbeddingService(backend="openai")
        vector_dir = os.path.join(os.path.dirname(__file__), "data", "vector_store_test")
        vector_store = VectorStore(embedding_service, persist_dir=vector_dir)
        print(f"    ✓ 向量存储初始化成功，维度: {embedding_service.get_dimension()}")
    except Exception as e:
        print(f"    ✗ 初始化失败: {e}")
        return
    
    # 2. 添加测试文档
    print("\n[2] 添加测试文档...")
    test_documents = [
        Document(
            id="doc_001",
            content="我今天在公司遇到了一个很烦人的客户，他一直投诉我们的产品。",
            metadata={"topic": "工作", "date": "2024-01-15"}
        ),
        Document(
            id="doc_002",
            content="我的朋友小明最近想学吉他，他问我有没有推荐的入门教程。",
            metadata={"topic": "朋友", "date": "2024-01-16"}
        ),
        Document(
            id="doc_003",
            content="最近工作压力太大了，我考虑换一份工作，或者休息一段时间。",
            metadata={"topic": "工作", "date": "2024-01-17"}
        ),
        Document(
            id="doc_004",
            content="小雪说她喜欢听音乐，尤其是古典音乐和爵士乐。",
            metadata={"topic": "小雪", "date": "2024-01-18"}
        ),
        Document(
            id="doc_005",
            content="我昨天去了一家新开的咖啡店，环境很不错，咖啡也很好喝。",
            metadata={"topic": "生活", "date": "2024-01-19"}
        ),
    ]
    
    try:
        vector_store.add_documents(test_documents)
        print(f"    ✓ 成功添加 {len(test_documents)} 个文档")
    except Exception as e:
        print(f"    ✗ 添加文档失败: {e}")
        return
    
    # 3. 测试三种检索方式
    print("\n[3] 测试检索功能...")
    
    test_queries = [
        "那个烦人的客户怎么了",
        "心情不好想换工作",
        "小明想学什么乐器",
    ]
    
    for query in test_queries:
        print(f"\n{'─' * 50}")
        print(f"查询: {query}")
        print(f"{'─' * 50}")
        
        # 向量检索
        print("\n[向量检索] 语义匹配:")
        vector_results = vector_store.search(query, top_k=3)
        for i, r in enumerate(vector_results, 1):
            print(f"  {i}. [分数:{r.score:.4f}] {r.document.content[:40]}...")
        
        # BM25检索
        print("\n[BM25检索] 关键词匹配:")
        bm25_results = vector_store.search_bm25(query, top_k=3)
        for i, r in enumerate(bm25_results, 1):
            print(f"  {i}. [分数:{r.score:.4f}] {r.document.content[:40]}...")
        
        # 混合检索
        print("\n[混合检索] RRF融合:")
        hybrid_results = vector_store.search_hybrid(query, top_k=3)
        for i, r in enumerate(hybrid_results, 1):
            print(f"  {i}. [分数:{r.score:.6f}] {r.document.content[:40]}...")
    
    # 4. 清理测试数据
    print("\n[4] 清理测试数据...")
    vector_store.clear()
    print("    ✓ 测试数据已清理")
    
    print("\n" + "=" * 60)
    print("  测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    test_rag_retrieval()
