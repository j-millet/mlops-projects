FROM nvcr.io/nvidia/tritonserver:26.11-py3

COPY ./models /models

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models"]