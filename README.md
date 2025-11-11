# Edge-Optimized Deep Learning Inference System for Hardware Acceleration

One-line pitch
Build and optimize deep learning models for efficient edge and hardware deployment. Demonstrates end-to-end pipeline: training, pruning, quantization, ONNX export, and profiling. Includes examples for TVM, OpenVINO, and a lightweight RAG/LLM demo skeleton.

Why this matters
- Shows the full chain from model design to hardware-aware deployment — exactly what a hardware+ML role needs.
- Demonstrates practical trade-offs: accuracy vs latency vs model size.
- Ready to extend to FPGA toolchains (Vitis), ASIC workflows, or production inference stacks.

What I built (files of interest)
- `train_cnn.py` — Train a compact CNN (PyTorch) on CIFAR-10 with optimizer, scheduler, and gradient clipping.
- `optimize.py` — Pruning and dynamic quantization examples.
- `export_onnx.py` — Export to ONNX and sanity-check with ONNX Runtime.
- `profile_inference.py` — Simple timing profiler to compare PyTorch and ONNX Runtime inference.
- `extensions/tvm_compile.py` — Skeleton TVM compilation example for ONNX models.
- `extensions/openvino_convert.sh` — Shell script to convert ONNX -> OpenVINO IR.
- `extensions/rag_demo.py` — RAG + quantization demo skeleton (LLM-aware extension).
- `recruiter_showcase.ipynb` — Notebook designed for recruiters to quickly see what you did and why it matters.

How this matches the Qualcomm role
- Practical experience with PyTorch, model optimization, and deployment workflows.
- Exposure to LLM workflows and RAG, plus conversion to hardware-friendly formats (ONNX, TVM, OpenVINO).
- Code shows ability to balance model design, software engineering, and hardware profiling.

Quick start
1. Setup
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
# optional extras for extensions:
pip install apache-tvm onnxruntime onnx transformers faiss-cpu
```

2. Train (quick)
```bash
python train_cnn.py --epochs 5 --batch-size 128 --save-path models/cnn.pth
```

3. Optimize -> Export -> Profile
```bash
python optimize.py --model-path models/cnn.pth --out-path models/cnn_optimized.pth
python export_onnx.py --model-path models/cnn_optimized.pth --onnx-path models/cnn.onnx
python profile_inference.py --model-path models/cnn_optimized.pth --onnx-path models/cnn.onnx
```

4. TVM / OpenVINO / FPGA
- See `extensions/FPGA_TVM_OPENVINO.md` and the example scripts in `extensions/` for the recommended workflow.

How to push to GitHub (script included)
- There's an `upload.sh` script included that initializes git and pushes to a repo named `edge-optimized-inference` under your GitHub username `Rinshn`. Edit remote if you choose a different name.

Contact
If you want, provide your GitHub repo name and I will generate a ready-to-run CI and a polished portfolio README tailored for Qualcomm applications.
