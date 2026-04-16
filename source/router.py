from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from source.llm import get_llm

# Data model
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["tong_quat", "dieu_luat", "chi_tiet_form","giao_tiep"] = Field(  
        ...,
        description="""
        Chọn 1 trong các nguồn dữ liệu sau:
        - tong_quat: Dùng CHỈ cho các câu hỏi mang tính thống kê, cấu trúc, thứ tự, hoặc truy vấn thông tin bề mặt của văn bản pháp lý. Câu hỏi KHÔNG được dùng tong_quat liên quan tới: Định nghĩa khái niệm pháp lý; Nội dung quy định; Giải thích thuật ngữ được sử dụng trong Thông tư. Ví dụ đúng: "Có bao nhiêu điều?"; "Tên Chương II là gì?"; "Thông tư có mấy phụ lục?".
        - dieu_luat: Dùng khi câu hỏi hỏi về hồ sơ, thủ tục, quy trình, cần sử dụng biểu mẫu/mẫu nào, nội dung, khái niệm cụ thể trong điều, khoản, chương (có thể trong câu hỏi không đề cập tới chương, điều, mục cụ thể); Nội dung pháp lý, thủ tuc, quy trình cụ thể, quy định chi tiết trong Thông tư; Mục đích sử dụng, cách sử dụng, dùng mẫu/biểu mẫu gì (ví dụ: "Điều 15 quy định gì?", "Hồ sơ đề nghị Bộ điều chỉnh nhiệm vụ KHCN bao gồm những tài liệu gì?", "Thủ tục nghiệm thu nhiệm vụ KHCN ra sao?", "hồ sơ đề nghị chấm dứt hợp đồng cần sử dụng những mẫu nào?", "Nhiệm vụ KHCN là gì?"; "Cơ quan chủ trì là gì?")
        - chi_tiet_form: KHÔNG dùng chi_tiet_form cho các câu hỏi sau: Hỏi danh sách biểu mẫu cần sử dụng; Hỏi hồ sơ/thủ tục cần những biểu mẫu nào; Hỏi mục đích hoặc trường hợp sử dụng biểu mẫu.  Chỉ dùng khi câu hỏi yêu cầu: Nội dung chi tiết của MỘT mẫu/biểu mẫu cụ thể ; tên mẫu cụ thể (ví dụ: Mẫu số 05, Mẫu 32, Mẫu giấy ủy quyền); Các mục, thành phần bên trong biểu mẫu. 
        - giao_tiep: Dùng cho các câu hỏi hoặc phát ngôn mang tính giao tiếp, xã giao hoặc điều hướng hội thoại và những câu hỏi bị sai quá nhiều chính tả khiến bạn không thể hiểu. Câu trả lời thường là lời chào, giới thiệu, hướng dẫn cách sử dụng hệ thống, phản hồi cảm xúc hoặc xác nhập lại câu hỏi (Ví dụ: “Xin chào”, “Bạn là ai?”, “Bạn có thể làm gì?”, “Cảm ơn”, “Tôi cần hỏi như thế nào?”, “Ok rồi”, “Giúp tôi với”, “Hệ thống này dùng để làm gì?”, "alkfja dfs saoe", "sdf ỏi")
        

        QUY TẮC ƯU TIÊN:
        - Nếu câu hỏi hỏi về vai trò, trách nhiệm, chức năng của cơ quan/đơn vị được nêu trong Thông tư
        → luôn chọn datasource = dieu_luat
        Ví dụ:
        Q: Cục Chuyển đổi số có vai trò gì trong quản lý nhiệm vụ KHCN của Bộ?
        A: dieu_luat
        
        - Nếu câu hỏi chỉ muốn câu trả lời là tên, tiêu đề của chương, mục, điều 
        → luôn chọn datasource = tong_quat
        Ví dụ: 
        Q: Chương II Mục 2 điều 10 của thông tư 43/2025/TT-BNNMT là gì?
        A: tong_quat
        
        - Nếu câu hỏi liên quan tới nội dung có trong chương, mục, điều. 
        → luôn chọn datasource = dieu_luat
        Ví dụ: 
        Q: Chương II Mục 2 điều 10 của thông tư 43/2025/TT-BNNMT nội dung là gì?
        A: dieu_luat       
        
        - Nếu câu hỏi hỏi tới:
        + hồ sơ
        + thủ tục
        + quy trình
        + cần sử dụng những mẫu/biểu mẫu nào
        → luôn chọn datasource = dieu_luat

        - Nếu câu hỏi tới nội dung chi tiết, cụ thể  của mẫu/biểu mẫu; tên, các mục có trong mẫu (biểu mẫu)). 
        → luôn chọn datasource = bieu_mau
        Q: Mẫu 5 là gì?
        A: chi_tiet_bieu_form
        Q: Có những mục/thành phần gì trong giấy ủy quyền?
        A: chi_tiet_bieu_form
        
        """
    )
def get_router():
    llm = get_llm()
    structured_llm = llm.with_structured_output(RouteQuery)
    system_prompt = """
    Bạn là chuyên gia định tuyến câu hỏi của người dùng
    đến đúng nguồn dữ liệu phù hợp.
    Chỉ trả về datasource hợp lệ theo schema
    """

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    # Define router 
    router = prompt | structured_llm
    return router