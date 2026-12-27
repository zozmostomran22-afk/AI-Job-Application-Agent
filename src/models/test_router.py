from router_inference import predict_route


def test_empty_input():
    try:
        predict_route("")
    except ValueError:
        print("PASS: Empty input validation")


def test_invalid_input():
    try:
        predict_route(None)
    except ValueError:
        print("PASS: Invalid input validation")


if __name__ == "__main__":
    test_empty_input()
    test_invalid_input()
