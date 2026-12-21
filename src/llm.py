def generate_care_reply(
    ticket_text: str,
    category: str,
    risk_score: float,
    action: str,
    policy_snippets: list[dict],
) -> str:
    """Grounded response formatter (offline-safe fallback; plug in API client if needed)."""
    top_policy = policy_snippets[0]["text"] if policy_snippets else "Follow standard care policy."
    if action == "escalate_refund_review":
        return (
            f"We've flagged your {category} request (risk={risk_score:.2f}) for priority refund review. "
            f"Policy guidance: {top_policy}"
        )
    return (
        f"Thanks for reaching out about {category}. "
        f"Policy guidance: {top_policy}"
    )