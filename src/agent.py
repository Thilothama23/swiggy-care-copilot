import re
from src.tools import tool_check_policy, tool_lookup_order, tool_lookup_ticket, tool_search

def extract_id(text: str, prefix: str):
    m = re.search(rf"{prefix}\d+", text.upper())
    return m.group(0) if m else None

def run_agent(user_msg: str):
    order_id = extract_id(user_msg, "ORD")
    ticket_id = extract_id(user_msg, "TKT")
    low = user_msg.lower()

    context = {}
    if order_id:
        context["order"] = tool_lookup_order(order_id)
    if ticket_id:
        context["ticket"] = tool_lookup_ticket(ticket_id)
    if not context:
        context["search"] = tool_search(user_msg)

    policy = None
    if "refund" in low or "missing" in low or "damaged" in low or "wrong" in low or "late" in low:
        reason = "missing" if "missing" in low else "damaged" if "damaged" in low else "wrong item" if "wrong" in low else "late" if "late" in low else user_msg
        policy = tool_check_policy(reason)

    reply = f"Got it: {user_msg}\n"
    if order_id or ticket_id:
        reply += f"Found context: {context}\n"
    else:
        reply += f"Search results: {context.get('search')}\n"
    if policy:
        reply += f"Policy check: refund_allowed={policy['refund_allowed']}\n"
    reply += "Next step: I can help with refund / escalation based on policy."
    return {"reply": reply, "context": context, "policy": policy}

if __name__ == "__main__":
    print(run_agent("My order ORD001627 is missing")["reply"])