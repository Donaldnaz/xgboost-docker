FROM public.ecr.aws/lambda/python:3.12

COPY lambda/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY lambda/lambda_function.py ${LAMBDA_TASK_ROOT}/

# Uncomment after src/train.py writes artifacts/model.ubj:
# COPY artifacts/model.ubj ${LAMBDA_TASK_ROOT}/model.ubj

CMD ["lambda_function.handler"]
