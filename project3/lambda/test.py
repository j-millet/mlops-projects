import time

import numpy as np
import requests

URL = "https://l22yyvof46as63il5c6qdk7e7u0gpswr.lambda-url.eu-north-1.on.aws/"


def prepare_input() -> np.ndarray:
    # Random noise, we only care about the speed of the model, not the accuracy of the predictions.
    return np.random.rand(3, 224, 224).astype(np.float32).reshape(1, 3, 224, 224)


if __name__ == "__main__":
    input_data = prepare_input().tolist()  # Convert to list for JSON serialization
    event = {"input_data": input_data}
    start = time.perf_counter()
    response = requests.post(URL, json=event)
    end = time.perf_counter()
    print(f"Time taken for inference: {end - start:.4f} seconds")
    print(response)
    print(response.content)

    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {response.json()}")
