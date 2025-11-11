# Minimal TVM compile example for an ONNX model.
# This is a skeleton. TVM must be installed in the environment for this to run.
# It loads models/cnn.onnx, compiles for 'llvm' target, and saves the compiled module.
#
# Usage: python extensions/tvm_compile.py --onnx-path models/cnn.onnx --out models/tvm_module

import argparse, os, numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx-path', type=str, required=True)
    parser.add_argument('--out', type=str, default='models/tvm_module')
    args = parser.parse_args()

    try:
        import onnx, tvm, tvm.relay as relay
    except Exception as e:
        print('TVM or onnx not installed:', e)
        return

    onnx_model = onnx.load(args.onnx_path)
    shape_dict = {'input': (1,3,32,32)}
    mod, params = relay.frontend.from_onnx(onnx_model, shape_dict)
    target = 'llvm'
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    os.makedirs(args.out, exist_ok=True)
    lib.export_library(os.path.join(args.out, 'deploy_lib.tar'))
    print('Saved TVM compiled module to', args.out)

if __name__ == '__main__':
    main()
