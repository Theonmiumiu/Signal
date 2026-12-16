FROM python:3.13-slim

# Keep numerical libraries within the two CPUs assigned to the experiment.
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

RUN python -m pip install --no-cache-dir \
    numpy==2.3.5 scipy==1.16.3 pandas==2.3.3 scikit-learn==1.7.2 \
    statsmodels==0.14.6 matplotlib==3.10.7 cloudpickle==3.1.2 jieba==0.42.1

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
