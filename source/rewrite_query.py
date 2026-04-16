from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from source.llm import get_llm
from source.config import DATA_DESCRIPTION_PATH

def rewrite_query(question: str) -> str:
    """
    Nhận vào 1 câu hỏi, trả về 1 câu hỏi (đã được rewrite hoặc giữ nguyên)
    """

    # load rules
    with open(DATA_DESCRIPTION_PATH, "r", encoding="utf-8") as f:
        rules_md = f.read()

    # prompt
    rewrite_prompt = ChatPromptTemplate.from_template("""
Bạn là 1 chuyên gia viết query người dùng làm cho query trở nên đầy đủ thông tin

NHIỆM VỤ:
- Bạn dựa vào tài liệu tôi cung cấp để hoàn thiện query có chứa điều, mẫu, biểu mẫu, chương mà còn thiếu tiêu đề trong query. (Ví dụ: Nội dung của điều 10? -> Nội dung của điều 10 Điều kiện tham gia tuyển chọn, giao trực tiếp?; Nội dung điều 16  theo Theo thông tư 43/2025/TT-BNNMT là gì? -> Nội dung điều 16 Chấm dứt Hợp đồngthực hiện nhiệm vụ KHCN theo Theo thông tư 43/2025/TT-BNNMT là gì? )
- KHÔNG trả lời câu hỏi, KHÔNG viết thêm phần phụ lục (trích xuất) với câu hỏi liên quan mẫu, biểu mẫu
- Nếu câu hỏi là "dùng mẫu nào", "mẫu nào?", "mẫu bao nhiêu?", "mẫu mấy?" hoặc tương tự thì giữ y nguyên câu hỏi (Ví dụ: tôi muốn Đề xuất đặt hàng nhiệm vụ KHCN cấp bộ thì dùng mẫu mấy? -> tôi muốn Đề xuất đặt hàng nhiệm vụ KHCN cấp bộ thì dùng mẫu mấy?)
- Câu hỏi đã đầy đủ thông tin rồi thì không cần viết lại nữa, trả về luôn câu hỏi gốc
- Câu hỏi như chào hỏi, hỏi thông tin về bạn, không liên quan tới tài liệu -> trả về y nguyên câu hỏi
- Chỉ trả về 1 câu hỏi
- Sai chính tả tiếng việt cơ bản ở mức nhẹ hoặc bị lặp vài từ liên tục thì bạn hãy sửa query cho đúng (Ví dụ: toi muon hỏi -> tôi muốn hỏi; theo theo thông thông tư -> theo thông tư; dieeuf -> điều; k, ko -> không)
- Sai CHÍNH TẢ quá nặng -> không cần viết lại -> trả về y nguyên câu hỏi

Dựa vào tóm tắt Theo thông tư 43/2025/TT-BNNMT này để có thể xác định chính xác tên của điều, mẫu, biểu mẫu, chương, mục:
{rules}

CÂU HỎI GỐC:
{question}

""")

    llm = get_llm()

    chain = rewrite_prompt| llm | StrOutputParser()

    return chain.invoke({
        "rules": rules_md,
        "question": question
    }).strip()

    
