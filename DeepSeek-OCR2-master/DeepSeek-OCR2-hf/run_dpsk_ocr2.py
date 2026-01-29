from transformers import AutoModel, AutoTokenizer
import torch
import os


os.environ["CUDA_VISIBLE_DEVICES"] = '0'

model_name = 'deepseek-ai/DeepSeek-OCR-2'


device = "cpu"

import torch

# monkey patch for cuda
if torch.backends.mps.is_available():
    # 强制让 .cuda() 变成 .to("cpu")
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.to(device)
    # 屏蔽 autocast 的 cuda 警告
    orig_autocast = torch.amp.autocast

    def mps_autocast(*args, **kwargs):
        if 'device_type' in kwargs and kwargs['device_type'] == 'cuda':
            kwargs['device_type'] = device
        return orig_autocast(*args, **kwargs)
    torch.amp.autocast = mps_autocast


tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation='eager',
    trust_remote_code=True,
    use_safetensors=True).to(device)

model = model.eval().to(device).to(torch.bfloat16)


# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
image_file = 'ds_ocr2_readme.png'
output_path = './output/'


res = model.infer(
    tokenizer,
    prompt=prompt,
    image_file=image_file,
    output_path=output_path,
    base_size=1024,
    image_size=768,
    crop_mode=True,
    save_results=True)
