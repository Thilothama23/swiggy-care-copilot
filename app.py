import streamlit as st
from src.agent import run_agent

st.set_page_config(page_title="Swiggy Care Copilot", page_icon="🍔")
st.title("🍔 Swiggy Care Copilot")
st.write("Ask about your order or support ticket. Example: My order ORD001627 is missing")

if "chat" not in st.session_state:
    st.session_state.chat = []

msg = st.text_input("Your question:", key="q")
if st.button("Send") and msg:
    result = run_agent(msg)
    st.session_state.chat.append(("You", msg))
    st.session_state.chat.append(("Copilot", result["reply"]))

for who, text in st.session_state.chat:
    st.markdown(f"**{who}:** {text}")