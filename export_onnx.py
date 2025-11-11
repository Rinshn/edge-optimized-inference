# Export a PyTorch model to ONNX and perform a simple ONNX Runtime inference check
# Usage:
# python export_onnx.py --model-path models/cnn_optimized.pth --onnx-path models/cnn.onnx

import argparse, torch
import numpy as np
from utils import SmallCNN

def load_model(path, device):
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def export_onnx(model, onnx_path):
    dummy_input = torch.randn(1,3,32,32)
    torch.onnx.export(model, dummy_input, onnx_path, opset_version=11,
                      input_names=['input'], output_names=['output'], dynamic_axes={'input':{0:'batch_size'}, 'output':{0:'batch_size'}})
    print('Exported ONNX model to', onnx_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--onnx-path', type=str, required=True)
    args = parser.parse_args()

    device = torch.device('cpu')
    model = load_model(args.model_path, device)
    export_onnx(model, args.onnx_path)

    # quick sanity run using onnxruntime if available
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(args.onnx_path)
        inp = np.random.randn(1,3,32,32).astype(np.float32)
        out = sess.run(None, {'input': inp})
        print('ONNX Runtime shape:', [o.shape for o in out])
    except Exception as e:
        print('ONNX runtime check skipped:', e)
