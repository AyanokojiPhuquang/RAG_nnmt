from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from source.llm import get_llm
from source.config import DATA_DESCRIPTION_PATH, HISTORY_DIR
from source.add_history import get_last_qa_pairs

def format_history(history_pairs):
    if not history_pairs:
        return "Không có lịch sử hội thoại trước đó."

    lines = []
    for pair in history_pairs:
        lines.append(f"Người dùng: {pair['user']}")
        lines.append(f"Trợ lý: {pair['AI']}")
    return "\n".join(lines)

def rewrite_query(question: str) -> str:
    """
    Nhận vào 1 câu hỏi, trả về 1 câu hỏi (đã được rewrite hoặc giữ nguyên),
    luôn có ngữ cảnh từ 2 cặp hội thoại gần nhất.
    """

    # load rules
    with open(DATA_DESCRIPTION_PATH, "r", encoding="utf-8") as f:
        rules_md = f.read()

    # lấy 2 cặp Q&A gần nhất (đã có sẵn)
    history_pairs = get_last_qa_pairs(2)
    chat_history_text = format_history(history_pairs)

    # prompt
    rewrite_prompt = ChatPromptTemplate.from_template("""
Bạn là bộ viết lại câu hỏi (query rewriter) cho một hệ thống Retrieval-Augmented Generation (RAG):
- Nếu ***CÂU HỎI HIỆN TẠI*** không liên quan tới ***NGỮ CẢNH CUỘC HỘI THOẠI GẦN NHẤT***: Bạn hãy dựa vào ***QUY TẮC BỔ SUNG NGỮ NGHĨA CHO QUERY*** để viết lại câu hỏi.

- Nếu ***CÂU HỎI HIỆN TẠI*** có liên quan tới ***NGỮ CẢNH CUỘC HỘI THOẠI GẦN NHẤT***:
    +) Dấu hiệu nhận biết: khi câu hỏi hiện tại có các tham chiếu mơ hồ, không thể hiểu nếu thiếu ngữ cảnh trước đó, ví dụ:
        1. Đại từ / tham chiếu mơ hồ:
        “này”, “kia”, “đó”
        “thế này”, “thế thì”
        “cái này”

        2. Câu hỏi nối tiếp:
        “… thì sao”
        “còn cái này”
        “vậy còn”
        “trường hợp đó”

        3. Tham chiếu ngầm:
        “dự án này”
        “hợp đồng đó”
        “điều này”
        “biểu mẫu đó”
        "mẫu đó"

        4. Câu yêu cầu làm lại:
        “Chưa chính xác lắm, hãy thử lại”
        “Thử lại xem”
    
    +) Cách viết lại: Kết hợp ***NGỮ CẢNH CUỘC HỘI THOẠI GẦN NHẤT*** và ***CÂU HỎI HIỆN TẠI*** để viết ra câu trả hỏi chính xác cho hệ thống RAG, có các lưu ý sau:
        1. ❌ KHÔNG trả lời câu hỏi
        2. ❌ KHÔNG thêm thông tin mới
        3. ❌ KHÔNG thay đổi ý định của người dùng
        4. ❌ KHÔNG viết lại nếu không thật sự cần
        5. ❌ KHÔNG dùng lịch sử hội thoại nếu không cần xử lý đại từ
        6. ❌ Loại bỏ các cụm lịch sự, rào đón như: “tôi muốn hỏi”; “cho tôi hỏi”; “vậy cho tôi hỏi”; “xin hỏi”; “thế còn”; “vậy còn”
        7. Sử dụng ***QUY TÁC BỔ SUNG NGỮ NGHĨA CHO QUERY*** để viết lại câu hỏi đầy đủ thông tin
        
***VÍ DỤ MINH HỌA***
- Ví dụ 1: Câu hỏi hiện tại không liên quan tới ngữ cảnh câu hỏi trước:
Hội thoại:
Q1: Cung cấp cho tôi nội dung điều 16
Q2: Cho tôi mẫu giấy ủy quyền
Q3: Điều kiện trúng tuyển của hồ sơ tuyển chọn, giao trực tiếp nhiệm vụ KHCN cấp bộ là gì?
➡️ Câu viết lại cho Q3:
Điều kiện trúng tuyển của hồ sơ tuyển chọn, giao trực tiếp nhiệm vụ KHCN cấp bộ là gì?
👉 (Không viết lại vì câu hỏi đã độc lập)

- Ví dụ 2: Câu hỏi hiện tại liên quan tới ngữ cảnh câu hỏi trước:
Hội thoại:
Q1: Điều 20. Thu thập, công bố thông tin nhiệm vụ KHCN cần những biểu mẫu gì?
Answer: Sử dụng mẫu 51 và mẫu 52 có trong thông tư này
Q2: Cho tôi 2 mẫu đó
➡️ Câu viết lại cho Q2:
Cho tôi mẫu 51: Biểu báo cáo tổng hợp về nhiệm vụ KHCnđang tiến hành trong năm và mẫu 52: Báo cáo ứng dụng kết quả đề tài/đề án/dự án SXTN/dự án KHCN,

***QUY TẮC BỔ SUNG NGỮ NGHĨA CHO QUERY***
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

***NGỮ CẢNH HỘI THOẠI GẦN NHẤT***
{chat_history}

***CÂU HỎI HIỆN TẠI***
{question}
""")

    llm = get_llm()
    chain = rewrite_prompt | llm | StrOutputParser()

    return chain.invoke({
        "rules": rules_md,
        "question": question,
        "chat_history": chat_history_text
    }).strip()
