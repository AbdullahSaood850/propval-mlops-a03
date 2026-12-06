#!/usr/bin/env bash
# Plan B helper (SageMaker notebook instance): create ~/sk12, a small conda env
# whose library versions match the SageMaker scikit-learn 1.2-1 serving
# container, so a model trained on the notebook unpickles cleanly on the
# serverless endpoint. Python is pinned to 3.10 because scikit-learn 1.2.1 has
# no wheels for 3.12+.
#   bash aws/make_sklearn12_env.sh        (~2-4 min)
set -euo pipefail

ENV="$HOME/sk12"
if [ ! -x "$ENV/bin/python" ]; then
  echo ">>> Creating conda env $ENV (python 3.10)"
  conda create -y -q -p "$ENV" python=3.10 pip >/dev/null
fi
"$ENV/bin/python" -m pip install -q \
  scikit-learn==1.2.1 numpy==1.24.4 scipy==1.10.1 pandas==1.5.3 joblib==1.2.0
"$ENV/bin/python" -c "import sys, sklearn, numpy, pandas; print('sk12 ready: python', sys.version.split()[0], '| sklearn', sklearn.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__)"
