# Telligram

Telligram 根据单词和文本提示生成文字图形（calligram）。程序先优化字母骨架的布局，再划分字母区域、刻出笔画间的留白，最后导出整体 SVG 和可逐字编辑的 SVG。

## 环境准备

建议使用 Python 3.10 或 3.11。完整流程需要支持 CUDA 的 PyTorch 和 [DiffVG 的 Python 绑定](https://github.com/BachiLi/diffvg)（`pydiffvg`）。SVG 预览与校验需要系统安装 Cairo。以下命令均在仓库根目录执行。

```sh
python -m pip install "numpy<2" scipy pillow scikit-image opencv-python cairosvg shapely matplotlib tqdm diffusers transformers accelerate peft sentencepiece huggingface_hub
```

## 下载模型权重

**仓库附带 [36 份字形骨架](assets/skeletons/)，模型权重需单独下载。** 阶段 1 使用 [DeepFloyd/IF-I-M-v1.0（Hugging Face 官方下载页）](https://huggingface.co/DeepFloyd/IF-I-M-v1.0)。

登录 Hugging Face，在模型页面接受访问条款后，用同一账号通过 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli#hf-download) 下载模型。

```sh
hf auth login
hf download DeepFloyd/IF-I-M-v1.0 --local-dir models/DeepFloyd__IF-I-M-v1.0
```

已有权重时可跳过下载。将下方的 `--if_model_path` 指向包含 `model_index.json`、`unet/`、`text_encoder/`、`tokenizer/` 和 `scheduler/` 的本地模型目录，保留 FP16 权重文件。

## 运行流程

### 1. 优化字母布局

以单词 `camel` 为例，`--text` 指定要排版的文字，`--prompt` 描述期望形成的图形。

```sh
python stage1/test_train_copy_sep.py --text camel --prompt "a camel in side view, solid silhouette, white background" --npz_dir assets/skeletons --if_model_path models/DeepFloyd__IF-I-M-v1.0 --device cuda --out_dir runs/camel/stage1 --iters 2000 --topo_every 400 --seed 42
```

### 2. 分配字母区域并生成刻线

在 `runs/camel/stage1/step2_cache/` 中选择优化后的 `pre_topo_last_input_XXXX.npz` 快照。`0000` 是初始布局。以下命令以第 2000 步为例，从同一快照导出白底黑色前景的轮廓图。若选择其他步数，请同步修改命令和配置中的编号。

```sh
python -c "import numpy as np; from PIL import Image; p='runs/camel/stage1/step2_cache/pre_topo_last_input_2000'; m=np.load(p+'.npz')['mask_fill_11RR']; Image.fromarray(np.where(m>=0.5,0,255).astype('uint8')).save(p+'.png')"
```

将以下配置保存为仓库根目录下的 `camel.json`。`std_dir` 与阶段 1 的 `--npz_dir` 指向同一套字形。

```json
{
  "letters": "camel",
  "std_dir": "assets/skeletons",
  "target_npz": "runs/camel/stage1/step2_cache/pre_topo_last_input_2000.npz",
  "input_png": "runs/camel/stage1/step2_cache/pre_topo_last_input_2000.png",
  "out_dir": "runs/camel/stage2"
}
```

```sh
python stage2/run_release_region_voronoi.py camel.json
```

### 3. 导出 SVG

```sh
python stage3/build_stitched_svg.py --stage2-dir runs/camel/stage2 --body-mask runs/camel/stage2/region_input_mask_white.png --out-dir runs/camel/stage3
```

结果保存在 `runs/camel/stage3/`。打开 `final_stitched_preview_white.png` 查看预览。
