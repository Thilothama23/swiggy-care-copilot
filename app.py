from src.agent import run_agent


def main():
    samples = [
        ("ORD-1001", "my refund is pending for 4 days", {"delay_min": 25}),
        ("ORD-1002", "app otp not coming on login", {"delay_min": 0}),
    ]
    for order_id, text, ctx in samples:
        result = run_agent(text, ctx, user_id=order_id)
        print(f"{order_id} -> {result['response']}")


if __name__ == "__main__":
    main()