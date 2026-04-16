import gradio as gr
import requests

API_URL = "http://localhost:32026/ask"


def chat(message, history):
    """Send message to the API and return the response."""
    try:
        response = requests.post(API_URL, json={"question": message})
        response.raise_for_status()
        data = response.json()
        return data.get("answer", "No answer received")
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to the API. Make sure the server is running on localhost:32026"
    except requests.exceptions.RequestException as e:
        return f"Error: {str(e)}"


demo = gr.ChatInterface(
    fn=chat,
    title="RAG Chatbot",
    description="Ask questions and get answers from the RAG API",
    examples=["Thông tư 43/2025/TT-BNNMT quy định về quản lý những loại nhiệm vụ khoa học và công nghệ nào?"],
)

if __name__ == "__main__":
    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=32027,
    )
