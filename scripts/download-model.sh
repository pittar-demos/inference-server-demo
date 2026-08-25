#!/bin/bash

# Usage: ./download-model.sh <model-name> <model-directory>
if [ $# -ne 2 ]; then
  echo "Usage: $0 <model-name> <model-directory>"
  exit 1
fi

MODEL="$1"
MODEL_DIR="$2"

# Create PipelineRun YAML inline and apply it
cat <<EOF | oc apply -n inference-demo -f -
apiVersion: tekton.dev/v1beta1
kind: PipelineRun
metadata:
  name: download-model-$MODEL_DIR
spec:
  pipelineRef:
    name: download-model
  params:
  - name: MODEL
    value: "$MODEL"
  - name: MODEL_DIR
    value: "$MODEL_DIR"
  workspaces:
  - name: model
    persistentVolumeClaim:
      claimName: models
EOF

