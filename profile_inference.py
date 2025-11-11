# Simple timing profiler to compare PyTorch CPU inference and ONNX Runtime
# Usage:
# python profile_inference.py --model-path models/cnn_optimized.pth --onnx-path models/cnn.onnx --runs 50

import argparse, time
import torch
import numpy as np
from utils import SmallCNN

def time_pytorch(model, runs=50):
    model.eval()
    inp = torch.randn(1,3,32,32)
    timings = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.time()
            _ = model(inp)
            t1 = time.time()
            timings.append(t1-t0)
    return np.mean(timings), np.std(timings)

def time_onnx(onnx_path, runs=50):
    try:
        import onnxruntime as ort
    except ImportError:
        return None, None
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    inp = np.random.randn(1,3,32,32).astype(np.float32)
    # warmup
    sess.run(None, {'input': inp})
    timings = []
    for _ in range(runs):
        t0 = time.time()
        _ = sess.run(None, {'input': inp})
        t1 = time.time()
        timings.append(t1-t0)
    return np.mean(timings), np.std(timings)

def load_model(path):
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--onnx-path', type=str, required=True)
    parser.add_argument('--runs', type=int, default=50)
    args = parser.parse_args()

    model = load_model(args.model_path)
    pyt_mean, pyt_std = time_pytorch(model, runs=args.runs)
    onnx_mean, onnx_std = time_onnx(args.onnx_path, runs=args.runs)

    print(f'PyTorch CPU mean inference time: {pyt_mean*1000:.3f} ms ± {pyt_std*1000:.3f} ms')
    if onnx_mean is not None:
        print(f'ONNX Runtime mean inference time: {onnx_mean*1000:.3f} ms ± {onnx_std*1000:.3f} ms')
    else:
        print('ONNX Runtime not available. Install onnxruntime to compare.')
