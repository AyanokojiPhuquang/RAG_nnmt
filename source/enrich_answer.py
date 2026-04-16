import json
import re
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from source.llm import get_llm
from source.r2_storage import generate_doc_link


def enrich_with_doc_links(answer: str) -> str:
    """Use LLM to detect template references in the answer, then append download links."""
    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        "Phân tích câu trả lời sau và trích xuất danh sách các mẫu biểu mẫu được đề cập.\n"
        'Chỉ trả về JSON array chứa các mã mẫu theo format "mau_XX" (2 chữ số).\n'
        "Nếu không có mẫu nào, trả về [].\n\n"
        "Ví dụ:\n"
        '- "Mẫu 05", "Mẫu số 05", "mẫu 5" -> ["mau_05"]\n'
        '- "Mẫu 32 và Mẫu 50" -> ["mau_32", "mau_50"]\n'
        '- "Không có mẫu nào" -> []\n\n'
        "Câu trả lời:\n{answer}\n\nJSON array:"
    )

    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"answer": answer})

    try:
        match = re.search(r"\[.*?\]", result, re.DOTALL)
        if not match:
            return answer
        doc_types = json.loads(match.group())
    except (json.JSONDecodeError, AttributeError):
        return answer

    if not doc_types:
        return answer

    links = []
    for doc_type in doc_types:
        doc_type = doc_type.strip()
        if re.match(r"^mau_\d{2}$", doc_type):
            try:
                url = generate_doc_link(doc_type)
                label = doc_type.replace("mau_", "Mẫu ")
                links.append(f"- {label}: {url}")
            except Exception:
                continue

    if links:
        answer += "\n\n📎 Link tải biểu mẫu:\n" + "\n".join(links)

    return answer
