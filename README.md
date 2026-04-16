## SNOTE_LLM

### 1. Giới thiệu
Repo này cung cấp **API hỏi đáp** về thông tin Trường Đại học Thủy Lợi (ví dụ: học phí, khen thưởng, kỷ luật...).  
Người học đặt câu hỏi → hệ thống **truy xuất dữ liệu** liên quan → mô hình ngôn ngữ lớn (ChatGPT) sinh phản hồi.

---

### 2. Chức năng chính
- Cung cấp API hỏi đáp (độ trễ hiện tại ~5s)  
- Highlight các nội dung được truy xuất và LLM sử dụng để trả lời → tăng tính minh bạch, tin cậy  
- Lưu trữ feedback của người học để cải thiện hệ thống  

---

### 3. Công nghệ sử dụng
- **Ngôn ngữ**: Python  
- **Framework**: FastAPI  
- **Triển khai**: Docker  
- **Cơ sở dữ liệu vector**: ChromaDB  

---

### 4. TODO
- [ ] Tối ưu tốc độ API (mục tiêu < 3s)  
- [ ] Hoàn thiện tính năng highlight nguồn dữ liệu  
- [ ] Triển khai module lưu feedback vào DB  
- [ ] Tăng cường độ chính xác và xây dựng cơ chế kiểm soát ảo giác của LLM  
- [ ] Định nghĩa guideline trả lời thống nhất  
- [ ] Benchmark mô hình mã nguồn mở thay thế ChatGPT
