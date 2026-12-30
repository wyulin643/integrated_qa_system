# 该脚本核心功能: 统一管理RAG流程中所需的各类Prompt模板.
# 作用: 通过 LangChain PromptTemplate 创建不同场景的提示词(直接检索, HyDE, 子查询, 回溯问题),
#      后续只需传入具体参数(上下文, 问题等)即可生成符合需求的提示词, 避免重复编写.


from langchain_core.prompts import PromptTemplate


class RAGPrompts:
    # 1. 基础 RAG 回答模板 -> 根据上下文生成答案, 无上下文则用自身知识, 无法回答时返回客服信息.
    @staticmethod
    def rag_prompt():
        return PromptTemplate(
            template="""
                你是一个智能助手，帮助用户回答问题。请参考用户的助手的对话历史和上下文回答问题。
                如果提供了上下文，请基于上下文回答；如果没有上下文，请直接根据你的知识回答。
                如果答案来源于检索到的文档，请在回答中说明。

                对话历史: {history}
                上下文: {context}
                问题: {question}

                如果无法回答，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”
                回答:
                """,
            input_variables=["context", "history", "question", "phone"],
        )

    # 2. HyDE 假设答案生成模板 -> 生成查询时的'假设性答案', 提升后续检索精度.
    @staticmethod
    def hyde_prompt():
        return PromptTemplate(
            template="""
            假设你是用户，想了解以下问题，请生成一个简短的假设答案：
            问题: {query}
            假设答案:
            """,
            input_variables=["query"],
        )

    # 3. 子查询生成模板 -> 将长/复杂查询拆分为多个简单子查询, 便于分别检索.
    @staticmethod
    def subquery_prompt():
        return PromptTemplate(
            template="""
            将以下复杂查询分解为多个简单子查询，每行一个子查询：
            查询: {query}
            子查询:
            """,
            input_variables=["query"],
        )

    # 4. 回溯问题模板 -> 将复杂/冗长查询简化为简短问题, 提升检索关键词集中度.
    #    注意: HyDE / 子查询 / 回溯问题属于策略内的 query 变换, 不是检索前的 query 改写.
    @staticmethod
    def backtracking_prompt():
        return PromptTemplate(
            template="""
            将以下复杂查询简化为一个更简单的问题：
            查询: {query}
            简化问题:
            """,
            input_variables=["query"],
        )

    # 5. query 改写模板 -> 检索前结合对话历史, 消解指代/补全省略, 输出独立可检索的问题.
    @staticmethod
    def query_rewrite_prompt():
        return PromptTemplate(
            template="""
            你是查询改写模块，负责把多轮对话中的当前问题改写为一个不依赖对话历史、可独立检索的完整问题。

            长期对话摘要:
            {summary}

            最近对话:
            {history}

            当前问题: {query}

            改写规则:
            1. 根据长期摘要和最近对话消解当前问题中的代词（如"它""这个""那门课"）和省略信息，补全明确的主语、对象或限定条件。
            2. 只改写问题，不回答问题；不要添加对话历史中没有依据的新信息。
            3. 保持用户原始意图不变，不要扩写、不要拆成多个问题、不要改变提问角度。
            4. 如果当前问题本身已经完整独立，原样返回。
            5. 只输出改写后的问题，不要输出任何解释、前缀或引号。

            改写后的问题:
            """,
            input_variables=["summary", "history", "query"],
        )

    # 6. 对话长期摘要模板 -> 触发压缩时, 把旧摘要和新增对话合并成新的滚动摘要.
    @staticmethod
    def history_summary_prompt():
        return PromptTemplate(
            template="""
            你是对话记忆摘要助手。请把「已有长期摘要」与「新增对话」合并成一份新的长期摘要。

            要求:
            1. 合并而不是覆盖：保留已有长期摘要中仍然有效的用户目标、背景事实、偏好和约束。
            2. 重点记录：用户身份或目标、课程或学科、已确认的事实和结论、未解决的问题。
            3. 删去寒暄、重复内容和无关细节，语言简洁，分条列要点。
            4. 不要编造对话中没有的信息，不要输出解释过程，只输出新的摘要正文。

            已有长期摘要:
            {old_summary}

            新增对话:
            {history}

            新的长期摘要:
            """,
            input_variables=["old_summary", "history"],
        )


# 测试代码.
if __name__ == '__main__':
    # 测试1: 基础 RAG 回答模板.
    rag_prompt = RAGPrompts.rag_prompt()
    result = rag_prompt.format(
        context="黑马程序员是一家IT培训机构, 主打Python, AI等课程",
        history="",
        question="这家机构的名字叫什么?",
        phone="13112345678",
    )
    print(result)
    print('♥️' * 30)

    # 测试2: HyDE 假设答案.
    hyde_prompt = RAGPrompts.hyde_prompt()
    result = hyde_prompt.format(query="向量数据库在海量数据下会出现哪些性能瓶颈？")
    print(result)
