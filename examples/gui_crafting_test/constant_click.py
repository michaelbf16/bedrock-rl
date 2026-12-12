"""A fixed click for checking that the evaluation runner works end to end."""


def predict(prompt, image):
    return {"action": "left_click", "coordinate": [500, 500]}
