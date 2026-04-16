from source.answer_pdf import gen_answer_pdf
from source.answer_rule import gen_answer_rule
from source.answer_overall import gen_answer_overall
from source.answer_conversational import gen_answer_conversational

def process_route(result, question):
    if result == "chi_tiet_form":
        return gen_answer_pdf(question)
    elif result == "dieu_luat":         
        return gen_answer_rule(question)
    elif result == "tong_quat":
        return gen_answer_overall(question)
    elif result == "giao_tiep":
        return gen_answer_conversational(question)
    else:
        return "Xin lỗi, tôi không thể xử lý câu hỏi này."
