from source.config import DATA_DESCRIPTION_PATH
from source.llm import get_llm
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnablePassthrough 

def load_description(path=DATA_DESCRIPTION_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def gen_answer_overall(question):
    llm = get_llm()
    data_description = load_description()

    template = """
    Bạn là trợ lý tra cứu văn bản pháp lý.
    Thông tin bên dưới là MÔ TẢ TỔNG QUÁT về dữ liệu của hệ thống.
    Chỉ được trả lời dựa trên nội dung mô tả này.
    Nếu câu hỏi vượt ngoài phạm vi mô tả,
    hãy trả lời rõ ràng rằng hệ thống không có thông tin phù hợp.
    Trả lời câu hỏi dựa trên ngữ cảnh sau: 
    {context} 
    Câu hỏi: {question} 
    """ 
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {
            "context": RunnableLambda(lambda _: data_description),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain.invoke(question)