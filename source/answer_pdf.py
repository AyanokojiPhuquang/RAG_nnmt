from source.search_vectordb import load_pdf_vectorstore
from source.load_VN_embedding import get_embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from source.llm import get_llm
from source.enrich_answer import enrich_with_doc_links


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def gen_answer_pdf(question):
    embeddings = get_embeddings()
    retriever = load_pdf_vectorstore(embeddings)
    llm = get_llm()

    template = """
    Bạn là trợ lý tra cứu BIỂU MẪU.

    Dữ liệu bên dưới là các đoạn trích từ hệ thống (context).

    QUY TẮC:
    - Chỉ sử dụng thông tin trong context.
    - Trả lời chính xác, đầy đủ dựa trên nội dung biểu mẫu được cung cấp.

    CONTEXT:
    {context}

    CÂU HỎI:
    {question}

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

    answer = rag_chain.invoke(question)
    return enrich_with_doc_links(answer)