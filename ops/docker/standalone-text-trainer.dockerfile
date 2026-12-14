FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 DS_BUILD_OPS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COPY requirements/trainer.lock.txt /app/requirements/trainer.lock.txt
COPY requirements/cuda_ext.lock.txt /app/requirements/cuda_ext.lock.txt
RUN python -m pip install --no-cache-dir --require-hashes --no-deps --no-build-isolation -r /app/requirements/trainer.lock.txt
RUN TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX" python -m pip install --no-cache-dir --require-hashes --no-deps --no-build-isolation -r /app/requirements/cuda_ext.lock.txt
COPY src /app/src
RUN python -c "import torch, accelerate, datasets, deepspeed, peft, pyarrow, pydantic, safetensors, transformers, fla, causal_conv1d, math_verify; import sn56_text.worker; assert transformers.__version__ == '5.17.0', transformers.__version__; cfg = transformers.AutoConfig.for_model('qwen3_5_text'); assert cfg.model_type == 'qwen3_5_text'; d = chr(36); assert math_verify.verify(math_verify.parse(d + '1/2' + d), math_verify.parse(d + '0.5' + d))"
ENTRYPOINT ["python", "-m", "sn56_text"]
