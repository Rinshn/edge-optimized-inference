FPGA / TVM / OpenVINO Integration Notes
--------------------------------------

This file contains guidance and lightweight example scripts for taking the ONNX model exported
from this repo and preparing it for hardware backends such as Xilinx FPGAs (Vitis), Intel OpenVINO,
or compiling with Apache TVM for optimized edge inference.

1) Export model to ONNX
   - Use export_onnx.py (already included) to create models/cnn.onnx

2) TVM (compile for CPU/ARM targets)
   - Install: pip install apache-tvm
   - Example workflow:
     - load ONNX -> relay -> build for target (llvm, llvm -mtriple=armv7l or aarch64)
     - run the module for latency measurement
   - See tvm_compile.py for a minimal compile example (may need local TVM installation).

3) OpenVINO (Intel)
   - Convert ONNX to OpenVINO IR using Model Optimizer (mo.py).
   - Example command:
     mo.py --input_model models/cnn.onnx --output_dir models/openvino_ir --data_type FP16
   - Run inference using OpenVINO runtime (python).

4) Vitis / Xilinx FPGA deployment
   - Use Vitis AI to quantize and compile models for Xilinx devices.
   - Typical steps: ONNX -> VAI Quantizer -> VAI Compiler -> Run on board
   - This requires Xilinx toolchain and access to target FPGA hardware.

Notes:
- The provided scripts are minimal and meant to be run where the corresponding toolchains are installed.
- Use model profiling outputs to decide quantization strategy (dynamic vs static).

