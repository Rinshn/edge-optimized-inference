#!/bin/bash
# Convert ONNX model to OpenVINO IR using Model Optimizer (mo.py)
# Requires OpenVINO installed and mo.py available in PATH
# Usage: bash extensions/openvino_convert.sh models/cnn.onnx models/openvino_ir

ONNX_PATH=$1
OUT_DIR=$2
mkdir -p $OUT_DIR
mo.py --input_model $ONNX_PATH --output_dir $OUT_DIR --data_type FP16
echo "Converted $ONNX_PATH to OpenVINO IR in $OUT_DIR"
