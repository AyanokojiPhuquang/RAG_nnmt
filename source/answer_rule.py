from source.search_vectordb import load_vectorstore
from source.load_VN_embedding import get_embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from source.llm import get_llm


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def gen_answer_rule(question):
    embeddings = get_embeddings()
    retriever = load_vectorstore(embeddings)
    llm = get_llm()

    template = """
        Quy ước:
    - Số thứ tự dạng "1., 2., 3." trong Điều là Khoản
    - Ký hiệu "a), b), c)" là Điểm của Khoản gần nhất
    - Xác định chính xác khoản để trả lời được câu hỏi liên quan tới điểm

    Trả lời câu hỏi dựa trên ngữ cảnh sau:
    {context}

    Câu hỏi: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnableLambda(lambda x: x)
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain.invoke(question)