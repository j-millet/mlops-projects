import time

import numpy as np
import tritonclient.http as httpclient


URL = "ec2-13-60-246-119.eu-north-1.compute.amazonaws.com:80"
MODEL = "resnet-classifier"


def prepare_input() -> np.ndarray:
    # Random noise, we only care about the speed of the model, not the accuracy of the predictions.
    return np.random.rand(3, 224, 224).astype(np.float32).reshape(1, 3, 224, 224)


def main():
    client = httpclient.InferenceServerClient(url=URL)
    input_data = prepare_input()
    inputs = [httpclient.InferInput("input", input_data.shape, "FP32")]
    inputs[0].set_data_from_numpy(input_data)
    outputs = [httpclient.InferRequestedOutput("output")]
    start = time.perf_counter()
    results = client.infer(model_name=MODEL, inputs=inputs, outputs=outputs)
    end = time.perf_counter()

    print(f"Time taken for inference: {end - start:.6f} seconds")
    print(f"Result logits: {results.as_numpy('output')}")


if __name__ == "__main__":
    main()
