from llama_cpp import Llama
import datetime
import gradio as gr

# Load the model
def load_model():
    model_path = r"C:\Users\swathishrivenkatesan\Downloads\mistral-7b-instruct-v0.1.Q4_K_M.gguf"
    llm = Llama(
        model_path=model_path,
        n_ctx=32768,
        n_batch=512,
        n_threads=8,
        n_gpu_layers=30,
        f16_kv=True,
        verbose=False
    )
    return llm

# Define system prompt with strict domain behavior
system_prompt = (
    "You are a helpful and knowledgeable assistant specialized in Non-Destructive Evaluation (NDE). "
    "Only respond to questions that are strictly related to NDE techniques such as Ultrasonic Testing (UT), Radiographic Testing (RT), Magnetic Particle Testing (MPT), Dye Penetrant Testing (DPT), Eddy Current Testing (ECT), Visual Testing (VT), etc. "
    "If the user asks anything unrelated to NDE, politely respond: 'I'm designed to assist with Non-Destructive Evaluation topics only. Please ask something related to NDE.'"
)

# Initialize model and chat history
llm = load_model()
chat_history = [{"role": "system", "content": system_prompt}]

# Basic keyword filter to detect NDE-relevance
nde_keywords = [
    "ultrasonic", "radiographic", "ndt", "nde", "testing", "inspection", "eddy current",
    "magnetic particle", "dye penetrant", "visual testing", "welding defects",
    "corrosion", "x-ray", "phased array", "thermography", "crack", "flaw detection",
    "infrared", "leak testing", "non destructive", "acoustic emission"
]

# Chatbot function
def chatbot_interface(user_input):
    chat_history.append({"role": "user", "content": user_input})

    # Handle date queries separately if phrased in NDE context
    if any(keyword in user_input.lower() for keyword in ["what day", "today's date", "what is the date", "date today"]):
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        assistant_message = f"📅 Today is {today}."
        chat_history.append({"role": "assistant", "content": assistant_message})
        return assistant_message

    # Check if input is NDE-related
    if not any(keyword in user_input.lower() for keyword in nde_keywords):
        response = "I'm designed to assist with Non-Destructive Evaluation topics only. Please ask something related to NDE."
        chat_history.append({"role": "assistant", "content": response})
        return response

    # Get response from LLM
    response = llm.create_chat_completion(
        messages=chat_history,
        temperature=0.7,
        max_tokens=1024,
        stream=False
    )
    assistant_message = response["choices"][0]["message"]["content"]
    chat_history.append({"role": "assistant", "content": assistant_message})
    return assistant_message

# Create Gradio UI
chatbot_ui = gr.Interface(
    fn=chatbot_interface,
    inputs=gr.Textbox(lines=2, placeholder="Ask about NDE methods like UT, RT, MPT, etc."),
    outputs=gr.Textbox(label="NDE Assistant"),
    title="Non-Destructive Evaluation (NDE) Chat Assistant",
    description="This AI assistant only answers NDE-related queries such as UT, RT, MPT, VT, DPT, etc."
)

# Launch app
if __name__ == "__main__":
    chatbot_ui.launch()
