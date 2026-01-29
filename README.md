<!-- markdownlint-disable first-line-h1 -->
<!-- markdownlint-disable html -->
<!-- markdownlint-disable no-duplicate-header -->


<div align="center">
  <img src="assets/logo.svg" width="60%" alt="DeepSeek AI" />
</div>


<hr>
<div align="center">
  <a href="https://www.deepseek.com/" target="_blank">
    <img alt="Homepage" src="assets/badge.svg" />
  </a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-OCR-2" target="_blank">
    <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DeepSeek%20AI-ffc107?color=ffc107&logoColor=white" />
  </a>

</div>

<div align="center">

  <a href="https://discord.gg/Tc7c45Zzu5" target="_blank">
    <img alt="Discord" src="https://img.shields.io/badge/Discord-DeepSeek%20AI-7289da?logo=discord&logoColor=white&color=7289da" />
  </a>
  <a href="https://twitter.com/deepseek_ai" target="_blank">
    <img alt="Twitter Follow" src="https://img.shields.io/badge/Twitter-deepseek_ai-white?logo=x&logoColor=white" />
  </a>

</div>



<p align="center">
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-OCR-2"><b>📥 Model Download</b></a> |
  <a href="https://github.com/deepseek-ai/DeepSeek-OCR-2/blob/main/DeepSeek_OCR2_paper.pdf"><b>📄 Paper Link</b></a> |
  <a href=""><b>📄 Arxiv Paper Link</b></a> |
</p>

<h2>
<p align="center">
  <a href="">DeepSeek-OCR 2: Visual Causal Flow</a>
</p>
</h2>

<p align="center">
<img src="assets/fig1.png" style="width: 600px" align=center>
</p>
<p align="center">
<a href="">Explore more human-like visual encoding.</a>       
</p>


## Contents
- [Install](#install)
- [vLLM Inference](#vllm-inference)
- [Transformers Inference](#transformers-inference)
  




## INSTALL

基于官方仓库 commit id : `bf9c3cce8d31bdcbca4271ef49f124071c0cd77a`

### 1. 使用 uv 安装虚拟环境

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 1.1 uv 安装 python3.12

```bash
uv python install 3.12.9 
# 创建虚拟环境
uv venv --python 3.12.9

# fish shell
source .venv/bin/activate.fish  
# bash shell 
source .venv/bin/activate
```

### 1.2 uv 国内源

在用户的配置目录中创建或修改 uv.toml 文件：

Linux/macOS: ~/.config/uv/uv.toml

Windows: %APPDATA%\uv\uv.toml

```toml
[[index]]
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
default = true
```

### 1.3 下载 仓库

```bash
# 下载 deepseek
git clone https://github.com/gwljt/DeepSeek-OCR-2-Mac.git
cd deepSeek-OCR-2-Mac
```

## 2. 安装 vllm

```bash
# 下载
git clone https://github.com/vllm-project/vllm.git
cd vllm
## DeepSeek-OCR-2官方版本使用的 vllm==v0.8.5
git checkout v0.8.5##  CPU 依赖 (Mac 运行 vLLM 主要基于 CPU/MPS)
uv pip install -r requirements/cpu.txt

# 3. 设置目标设备并从源码安装
export VLLM_TARGET_DEVICE=cpu
uv pip install -e .

# 到此 vllm已经装完
```

## 4. 安装 deepseek requirements.txt

```bash
# 刚才在 vllm目录里，现在退回到 deepSeek-OCR-2-Mac
cd ..
uv pip install -r requirements.txt

## 运行
cd DeepSeek-OCR2-master/DeepSeek-OCR2-hf
# 改目录下准备了 deepSeek-OCR2 readme的截图，运行成功会在当前目录生成output目录
python run_dpsk_ocr2.py
```
## 与原版比较
- 增加 monkey patch (run_dpsk_ocr2.py)
    * 由于Mac MPS 驱动暂不支持的特定数学算子，故将 将cuda 改为 cpu


## vLLM-Inference
- VLLM:
>**Note:** change the INPUT_PATH/OUTPUT_PATH and other settings in the DeepSeek-OCR2-master/DeepSeek-OCR2-vllm/config.py
```Shell
cd DeepSeek-OCR2-master/DeepSeek-OCR2-vllm
```
1. image: streaming output
```Shell
python run_dpsk_ocr2_image.py
```
2. pdf: concurrency (on-par speed with DeepSeek-OCR)
```Shell
python run_dpsk_ocr2_pdf.py
```
3. batch eval for benchmarks (i.e., OmniDocBench v1.5)
```Shell
python run_dpsk_ocr2_eval_batch.py
```

## Transformers-Inference
- Transformers
```python
from transformers import AutoModel, AutoTokenizer
import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
model_name = 'deepseek-ai/DeepSeek-OCR-2'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, _attn_implementation='flash_attention_2', trust_remote_code=True, use_safetensors=True)
model = model.eval().cuda().to(torch.bfloat16)

# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
image_file = 'your_image.jpg'
output_path = 'your/output/dir'

res = model.infer(tokenizer, prompt=prompt, image_file=image_file, output_path = output_path, base_size = 1024, image_size = 768, crop_mode=True, save_results = True)
```
or you can
```Shell
cd DeepSeek-OCR2-master/DeepSeek-OCR2-hf
python run_dpsk_ocr2.py
```
## Support-Modes
- Dynamic resolution
  - Default: (0-6)×768×768 + 1×1024×1024 — (0-6)×144 + 256 visual tokens ✅

## Main Prompts
```python
# document: <image>\n<|grounding|>Convert the document to markdown.
# without layouts: <image>\nFree OCR.
```




## Acknowledgement

We would like to thank [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR/), [Vary](https://github.com/Ucas-HaoranWei/Vary/), [GOT-OCR2.0](https://github.com/Ucas-HaoranWei/GOT-OCR2.0/), [MinerU](https://github.com/opendatalab/MinerU), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for their valuable models.

We also appreciate the benchmark [OmniDocBench](https://github.com/opendatalab/OmniDocBench).

## Citation

```bibtex
coming soon~
