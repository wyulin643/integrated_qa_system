# 该脚本是: RAG_QA系统的主入口.

import argparse
import os
import sys
import uuid

# 路径配置: 将项目根目录加入 sys.path, 保证直接运行本脚本也能导入 base / rag_qa
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from base.logger import logger
from mysql_qa import BM25Search, MySQLClient, RedisClient
from openai import OpenAI
from rag_qa.core.memory import ConversationMemory
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.vector_store import VectorStore


def main(query_mode=True, directory_path=None):
    """
    系统主入口, 控制两种运行模式:
    - 数据处理模式 (query_mode=False): 解析指定目录的文档, 切块并存入向量数据库.
    - 交互式查询模式 (query_mode=True): 接收用户问题, 调用 RAG 系统生成答案.
    :param directory_path: 数据处理模式下的文档根目录, 默认 /home/user9763/IT/EduData/rag_qa/data
    """
    if directory_path is None:
        directory_path = conf.RAG_DATA_DIR

    # 1. 初始化 LLM 客户端 (DeepSeek, OpenAI 兼容接口)
    client = None
    try:
        client = OpenAI(api_key=conf.LLM_API_KEY, base_url=conf.LLM_BASE_URL)
        if not conf.LLM_API_KEY:
            logger.warning("LLM_API_KEY 为空: 请检查 config.ini [llm] api_key 或 DEEPSEEK_API_KEY 环境变量")
    except Exception as e:
        logger.error(f"初始化 OpenAI 客户端失败 (请检查 API Key 和 Base URL): {e}")
        if query_mode:
            print("错误：无法初始化语言模型客户端，无法进入查询模式。")
            return

    # 2. 定义 LLM 调用函数, 供 RAG 系统使用
    def call_llm(prompt):
        if not client:
            logger.error("LLM 客户端未初始化，无法调用 call_llm")
            return "错误: LLM客户端不可用"
        try:
            # 思维链开关: config.ini [llm] thinking=disabled -> 关闭思考过程
            extra_body = {"thinking": {"type": conf.LLM_THINKING}} if conf.LLM_THINKING else None
            completion = client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."},
                    {"role": "user", "content": prompt},
                ],
                temperature=conf.LLM_TEMPERATURE,
                extra_body=extra_body,
            )
            if completion.choices and completion.choices[0].message:
                return completion.choices[0].message.content
            logger.error("LLM API 调用返回无效响应或空消息")
            return "错误: LLM返回无效响应"
        except Exception as e:
            logger.error(f"LLM API (call_llm) 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"

    # 3. 初始化 VectorStore 向量数据库
    try:
        vector_store = VectorStore(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            host=conf.MILVUS_HOST,
            port=conf.MILVUS_PORT,
            database=conf.MILVUS_DATABASE_NAME,
        )
    except Exception as e:
        logger.error(f"初始化 VectorStore 失败 (请检查 Milvus 连接配置): {e}")
        print("错误：无法连接到向量数据库，程序无法继续。")
        return

    # 4. 根据模式执行不同操作
    if not query_mode:
        # --- 数据处理模式 ---
        logger.info("进入数据处理模式...")
        try:
            from rag_qa.core.document_processor import process_documents
        except ImportError:
            logger.error("未找到 rag_qa/core/document_processor.py, 数据处理模块尚未实现")
            print("提示：rag_qa/core/document_processor.py 尚未实现，数据处理模式不可用（请自行补充文档加载与切分模块）。")
            return

        total_chunks_added = 0
        for source_dir in conf.VALID_SOURCES:
            dir_path = os.path.join(directory_path, f"{source_dir}_data")
            if os.path.exists(dir_path):
                logger.info(f"开始处理目录: {dir_path}")
                try:
                    chunks = process_documents(
                        dir_path,
                        conf.PARENT_CHUNK_SIZE,
                        conf.CHILD_CHUNK_SIZE,
                        conf.CHUNK_OVERLAP,
                    )
                    if chunks:
                        vector_store.add_documents(chunks)
                        total_chunks_added += len(chunks)
                        logger.info(f"成功处理目录 {dir_path}，添加了 {len(chunks)} 个文档块")
                    else:
                        logger.info(f"目录 {dir_path} 未发现有效文档或处理结果为空")
                except Exception as e:
                    logger.error(f"处理目录 {dir_path} 时出错: {e}")
            else:
                logger.warning(f"目录 {dir_path} 不存在，跳过处理")
        logger.info(f"数据处理完成，共添加了 {total_chunks_added} 个文档块到向量存储")
    else:
        # --- 交互式查询模式 ---
        if not client:
            print("错误：查询模式需要语言模型客户端，但初始化失败。")
            return

        logger.info("进入交互式查询模式...")
        try:
            rag_system = RAGSystem(vector_store, call_llm)
        except Exception as e:
            logger.error(f"初始化 RAGSystem 失败: {e}")
            print(f"错误：无法初始化 RAG 系统，无法进入查询模式: {e}")
            return

        # 初始化 BM25 FAQ 搜索组件 (MySQL + Redis); 初始化失败不影响 RAG 主流程
        bm25_search = None
        mysql_client = None
        try:
            mysql_client = MySQLClient()
            redis_client = RedisClient()
            bm25_search = BM25Search(redis_client, mysql_client)
        except Exception as e:
            logger.error(f"初始化 BM25 FAQ 搜索失败, 将跳过 FAQ 直接走 RAG: {e}")
            print("提示：BM25 FAQ 搜索初始化失败，将跳过 FAQ 检索，直接使用 RAG。")

        # 初始化对话记忆 (Redis 短期 + MySQL 长期摘要); 失败时本轮仍可问答, 只是不保存历史
        memory = None
        try:
            memory = ConversationMemory()
        except Exception as e:
            logger.error(f"初始化对话记忆失败, 本次会话不保存历史: {e}")
            print("提示：对话记忆初始化失败，本次会话不会保存对话历史。")

        user_id = os.getenv("CHAT_USER_ID", "local_user")
        session_id = os.getenv("CHAT_SESSION_ID") or uuid.uuid4().hex

        valid_sources = conf.VALID_SOURCES
        print("\n欢迎使用 EduRAG 交互式查询系统！")
        print(f"支持的学科类别：{valid_sources}")
        if memory is not None:
            print(f"当前会话: user_id={user_id}, session_id={session_id}")
        print("输入您的问题，或输入 'exit' 退出。")

        try:
            while True:
                try:
                    query = input("\n请输入您的问题：").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n输入结束，退出查询模式。")
                    break
                if query.lower() == "exit":
                    logger.info("用户退出查询模式")
                    print("再见！")
                    break

                # 0. 读取本轮对话记忆: MySQL 长期摘要 + Redis 最近对话
                summary, history = "", []
                if memory is not None:
                    try:
                        summary, history = memory.get_context(user_id, session_id)
                    except Exception as e:
                        logger.error(f"读取对话记忆失败, 本轮不使用历史: {e}")

                # 1. FAQ 优先: BM25 搜索命中直接返回答案, 未命中再走 RAG
                if bm25_search is not None:
                    try:
                        faq_answer, need_rag = bm25_search.search(
                            query, threshold=conf.FAQ_SIMILARITY_THRESHOLD
                        )
                    except Exception as e:
                        logger.error(f"BM25 FAQ 搜索异常, 跳过 FAQ 走 RAG: {e}")
                        faq_answer, need_rag = None, True
                    if faq_answer and not need_rag:
                        print("-" * 30)
                        print(f"问题: {query}")
                        print(f"回答（FAQ 命中）: {faq_answer}")
                        print("-" * 30)
                        if memory is not None:
                            memory.add_round(user_id, session_id, query, str(faq_answer))
                        continue

                # 2. FAQ 未命中 -> 进入 RAG 流程
                try:
                    source_filter_input = input(
                        f"请输入学科类别 ({'/'.join(valid_sources)}) (直接回车默认不过滤)："
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n输入结束，退出查询模式。")
                    break
                source_filter = None
                if source_filter_input:
                    if source_filter_input in valid_sources:
                        source_filter = source_filter_input
                        logger.info(f"用户选择了学科过滤: {source_filter}")
                    else:
                        logger.warning(f"无效的学科类别 '{source_filter_input}'，将不过滤")
                        print(f"提示：输入的学科 '{source_filter_input}' 无效，将不过滤。")

                try:
                    print("正在生成答案，请稍候...")
                    answer = rag_system.generate_answer(
                        query,
                        source_filter=source_filter,
                        history=history,
                        summary=summary,
                    )
                    print("-" * 30)
                    print(f"问题: {query}")
                    print(f"回答: {answer}")
                    print("-" * 30)
                    if memory is not None:
                        memory.add_round(user_id, session_id, query, str(answer))
                except Exception as e:
                    logger.error(f"处理查询 '{query}' 时失败: {str(e)}")
                    print("抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员。\n")
        finally:
            if mysql_client is not None:
                mysql_client.close()
            if memory is not None:
                memory.close()


# 程序的主入口: 解析命令参数, 决定运行模式
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EduRAG System Main Entry Point")
    parser.add_argument(
        '--data-processing', action='store_true', help='Run in data processing mode instead of query mode.'
    )
    parser.add_argument(
        '--data-dir', type=str, default=None, help='Path to the data directory (default: EduData/rag_qa/data).'
    )
    args = parser.parse_args()
    main(query_mode=(not args.data_processing), directory_path=args.data_dir)
