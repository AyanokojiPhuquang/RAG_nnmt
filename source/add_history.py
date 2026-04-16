import json
import os
from source.config import HISTORY_DIR

def load_history():
    if not os.path.exists(HISTORY_DIR):
        return []

    if os.path.getsize(HISTORY_DIR) == 0:
        return []

    try:
        with open(HISTORY_DIR, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return []


def save_history(user_msg, ai_msg):
    history = load_history()
    history.append({
        "user": user_msg,
        "AI": ai_msg
    })

    with open(HISTORY_DIR, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def get_last_qa_pairs(n=2):
    if not os.path.exists(HISTORY_DIR):
        return []

    if os.path.getsize(HISTORY_DIR) == 0:
        return []

    try:
        with open(HISTORY_DIR, "r", encoding="utf-8") as f:
            history = json.load(f)
    except json.JSONDecodeError:
        return []

    return history[-n:]
