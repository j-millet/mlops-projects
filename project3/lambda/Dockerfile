FROM public.ecr.aws/lambda/python:3.14

RUN pip install --upgrade pip

COPY . ${LAMBDA_TASK_ROOT}
WORKDIR ${LAMBDA_TASK_ROOT}

RUN pip install .

CMD ["main.handler"]