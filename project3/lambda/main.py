import json
from typing import Any

import numpy as np
import onnxruntime as ort

model_path = "./models/resnet-classifier/model.onnx"

model = ort.InferenceSession(model_path)

shape = (3, 224, 224)


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:

    input_data = event.get("input_data")

    if input_data is None:
        body = json.loads(event.get("body", "{}"))
        input_data = body.get("input_data")

    if input_data is None:
        return {
            "statusCode": 400,
            "body": {"message": "Missing 'input_data' in the event."},
        }

    input_data = np.array(input_data, dtype=np.float32)

    if input_data.shape != shape and input_data.shape != (1, *shape):
        return {
            "statusCode": 400,
            "body": {"message": f"Invalid input shape. Expected {('(batch)', *shape)}, got {input_data.shape}."},
        }

    prediction = model.run(None, {"input": input_data})

    predicted_output = prediction[0].tolist()  # Convert to list for JSON serialization

    return {
        "statusCode": 200,
        "body": {
            "output": predicted_output,
        },
    }


if __name__ == "__main__":

    def prepare_input() -> np.ndarray:
        # Random noise, we only care about the speed of the model, not the accuracy of the predictions.
        return np.random.rand(3, 224, 224).astype(np.float32).reshape(1, 3, 224, 224)

    # Example event for local testing
    test_event = {
        "input_data": prepare_input().tolist()  # Replace with appropriate input shape
    }
    test_context = None  # Context is not used in this example
    response = handler(test_event, test_context)
    print(response)
