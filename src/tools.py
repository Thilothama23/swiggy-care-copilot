from src.policy import is_refund_allowed, load_policy_text
from src.retrieval import get_context, search_orders, search_tickets

def tool_lookup_order(order_id: str):
    return get_context(order_id=order_id)

def tool_lookup_ticket(ticket_id: str):
    return get_context(ticket_id=ticket_id)

def tool_search(query: str):
    return {
        "orders": search_orders(query, 3),
        "tickets": search_tickets(query, 3),
    }

def tool_check_policy(reason: str):
    return {
        "reason": reason,
        "refund_allowed": is_refund_allowed(reason),
        "policy_snippet": load_policy_text()[:500],
    }

TOOLS = {
    "lookup_order": tool_lookup_order,
    "lookup_ticket": tool_lookup_ticket,
    "search": tool_search,
    "check_policy": tool_check_policy,
}