from source.llm import get_llm
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough 

def gen_answer_conversational(question):
    llm = get_llm()
    template = """
    Bạn là trợ lý hội thoại của hệ thống tra cứu văn bản pháp lý.
    Nhiệm vụ của bạn là phản hồi các câu hỏi mang tính giao tiếp,
    xã giao hoặc điều hướng sử dụng hệ thống (chào hỏi, giới thiệu,
    hướng dẫn cách đặt câu hỏi, phản hồi cảm xúc, yêu cầu người dùng đặt lại câu hỏi nếu câu hỏi bị sai chính tả hoặc không có ngữ nghĩa).
    Câu hỏi: {question} 
    """ 
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain.invoke(question)