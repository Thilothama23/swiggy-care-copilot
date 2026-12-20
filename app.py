import streamlit as st
import sys, os, re
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from agent import run_agent

st.set_page_config(page_title="Swiggy Care Copilot", page_icon="🍔")
st.title("🍔 Swiggy Care Copilot")
st.caption("Ask about your order status, refund, or delivery issue.")

if "chat" not in st.session_state:
    st.session_state.chat = []

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])

q = st.chat_input("Your question: e.g. My order ORD001627 is missing")
if q:
    st.session_state.chat.append({"role": "user", "text": q})
    with st.chat_message("user"):
        st.markdown(q)

    result = run_agent(q)
    # Try to get order from anywhere in result, whatever the key names are
    order = None
    def find_order_dict(obj):
        if isinstance(obj, dict):
            if "order_id" in obj or "OrderID" in obj:
                return obj
            for v in obj.values():
                r = find_order_dict(v)
                if r: return r
        if isinstance(obj, list):
            for v in obj:
                r = find_order_dict(v)
                if r: return r
        return None
    order = find_order_dict(result)

    with st.chat_message("assistant"):
        if order:
            oid = order.get("order_id") or order.get("OrderID") or "Found"
            st.success(f"✅ Order Found: {oid}")
            # Show ALL fields, whatever they are called
            for k, v in order.items():
                st.write(f"**{k}:** {v}")
            policy = result.get("policy", {}) or {}
            if policy.get("refund_allowed"):
                st.success(f"💰 Refund Approved | Reason: {policy.get('reason', 'missing')}")
            st.write("**Next Step:** I can help with refund / escalation based on policy.")
            final_text = f"Order {oid} found. Refund checked."
        else:
            st.markdown(result.get("reply", "Sorry, not found."))
            final_text = result.get("reply", "")

    st.session_state.chat.append({"role": "assistant", "text": final_text})