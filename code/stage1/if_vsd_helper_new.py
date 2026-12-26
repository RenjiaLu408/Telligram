# -*- coding: utf-8 -*-
"""
if_vsd_helper.py

基于 DeepFloyd IF-I-M-v1.0 的 LoRA-VSD 辅助类。

核心逻辑完全参考你给的 SCORE 版 deep_floyd.py 里的 DFDiffusion.get_vsd_loss：
- 载入 IFPipeline + DDIMScheduler
- 为 UNet 构建 LoRA（peft）
- 每次调用 vsd_loss():
    1) 给当前图像加噪得到 x_t
    2) 用 LoRA UNet 在当前 prompt 上做几步“局部微调”
    3) 用 base UNet 的 CFG 输出 和 LoRA UNet 的 text-only 输出 计算梯度
    4) 通过 MSE(latents, (latents - grad).detach()) 把 grad 施加到 latents 上
"""

import os
import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import huggingface_hub as _hfh
if not hasattr(_hfh, "cached_download"):
    from huggingface_hub import hf_hub_download as _hf_hub_download

    def _cached_download(*args, **kwargs):
        return _hf_hub_download(*args, **kwargs)

    _hfh.cached_download = _cached_download

from diffusers import IFPipeline, DDIMScheduler
from peft import LoraConfig, get_peft_model


def _force_peft_backend_compat() -> None:
    """
    仅修复 attention processor 里对 nn.Linear 误传 scale 参数的问题，
    避免触发其它模块的 PEFT 依赖分支（旧版 peft 可能缺失）。
    """
    try:
        from diffusers.models import attention_processor as _ap
        _ap.USE_PEFT_BACKEND = True
    except Exception:
        pass


class IFVSDHelper(nn.Module):
    """
    IF + LoRA-VSD Helper

    使用方式示例（配合你现在的 train_if_score_like_vsd.py 思路）：

        helper = IFVSDHelper(
            model_id_or_path=args.if_model_path,
            device=sd_device,
            precision_str="fp16",
            t_range=(0.02, 0.98),
            hf_download_ckpt=False,   # 如果本地已有模型
        )

        prompt_embeds = helper.encode_prompt(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or ""
        )

        loss_vsd, loss_vsd_val = helper.vsd_loss(
            latents=img,                 # 1x3xHxW, [0,1]
            prompt_embeddings=prompt_embeds,
            guidance_scale=7.0,
            grad_scale=1.0,
        )

    这里的 latents 其实就是当前优化的 RGB 图像（[0,1]），
    和你原来的 DFDiffusion 一致：直接对像素优化。
    """

    def __init__(
        self,
        model_id_or_path: str,
        device: torch.device,
        precision_str: str = "fp16",
        t_range: Tuple[float, float] = (0.02, 0.98),
        hf_download_ckpt: bool = False,
        lora_lr: float = 5e-5,   # 原来是 1e-4，这里我顺便改小一点
        lora_train_steps: int = 1,
        negative_prompt: str = "",
    ):

        super().__init__()

        _force_peft_backend_compat()

        # --------- dtype / device ----------
        self.device = torch.device(device)
        if precision_str.lower() == "fp16":
            self.dtype = torch.float16
        elif precision_str.lower() == "fp32":
            self.dtype = torch.float32
        else:
            # 默认 fp16，和原 deep_floyd 一致
            self.dtype = torch.float16
        self.default_negative_prompt = negative_prompt
        # --------- 判断本地 / 远程 ----------
        if os.path.isdir(model_id_or_path):
            # 本地目录
            local_files_only = True
        else:
            # repo id，是否允许在线下载由 hf_download_ckpt 控制
            local_files_only = not hf_download_ckpt

        # --------- 载入 Stage-1 IF Pipeline ----------
        # 和 DFDiffusion 一样：IFPipeline + variant="fp16"
        self.pipe: IFPipeline = IFPipeline.from_pretrained(
            model_id_or_path,
            variant="fp16",
            torch_dtype=torch.float16,    # 模型本体仍然用 fp16 权重
            local_files_only=local_files_only,
            legacy=False,
        )
        self.pipe.to(self.device)

        self.unet = self.pipe.unet
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder

        # --------- Scheduler ----------
        self.scheduler: DDIMScheduler = DDIMScheduler.from_pretrained(
            model_id_or_path,
            subfolder="scheduler",
            torch_dtype=self.dtype,
            local_files_only=local_files_only,
        )

        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.t_range = t_range
        self.min_step = int(self.num_train_timesteps * t_range[0])
        self.max_step = int(self.num_train_timesteps * t_range[1])
        self.alphas = self.scheduler.alphas_cumprod.to(self.device)

        # --------- LoRA for UNet ----------
        # 完全照你贴的 DFDiffusion 里的 target_modules
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            target_modules=[
                "to_q", "to_k", "to_v", "to_out.0",
                "proj_in", "proj_out",
                "ff.net.0.proj", "ff.net.2.proj"
            ],
        )
        # 用 deepcopy 的 UNet 建 LoRA 专家
        self.unet_lora = get_peft_model(copy.deepcopy(self.unet), lora_config)
        self.unet_lora.to(self.device, dtype=self.dtype)

        # 开启梯度检查点，减少中间激活的显存占用（diffusers 的 UNet2DCondition 支持）
        if hasattr(self.unet_lora, "enable_gradient_checkpointing"):
            self.unet_lora.enable_gradient_checkpointing()

        self.lora_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.unet_lora.parameters()),
            lr=lora_lr
        )
        self.lora_train_steps = lora_train_steps


    # ------------------------------------------------------------------
    # 文本编码：和 deep_floyd.py 一致，提供两种接口
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, prompt: str) -> torch.Tensor:
        """
        简单版：只要一个 prompt，对应 deep_floyd.py 的 get_text_embeds。
        返回 shape: [1, seq_len, dim]
        """
        tok = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        emb = self.text_encoder(tok.input_ids.to(self.device))[0]
        return emb
    @torch.no_grad()
    def get_text_embeds_VA(self, prompt: str, negative_prompt: str = ""):
        """
        兼容你原来的 DFDiffusion.get_text_embeds_VA 接口：
        返回 (prompt_embeds, negative_prompt_embeds) 两个 tensor。
        """
        prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
        )
        return prompt_embeds, negative_prompt_embeds
    @torch.no_grad()
    def encode_prompt(
        self,
        prompt: str,
        negative_prompt: str = ""
    ) -> torch.Tensor:
        """
        完整版：使用 IFPipeline 自带的 encode_prompt，
        返回 concat 过的 [neg, pos]，用于 VSD：

            prompt_embeddings: [2, seq_len, dim]
              prompt_embeddings[0] = negative / uncond
              prompt_embeddings[1] = positive / text cond

        这样就可以直接丢给 vsd_loss()，内部会按 SCORE 代码那样 .chunk(2)。
        """
        # IFPipeline.encode_prompt 支持输入 list[str]
        prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
            prompt=[prompt],
            negative_prompt=[negative_prompt] if negative_prompt is not None else None
        )
        # encode_prompt 返回的两个 tensor shape 均为 [B, seq, dim]，这里 B=1
        # 拼成 [2, seq, dim] 方便内部 .chunk(2)
        if negative_prompt_embeds is None:
            # 兜底：如果没有 neg，就用一个全零 embedding 当 uncond
            neg = torch.zeros_like(prompt_embeds)
        else:
            neg = negative_prompt_embeds

        prompt_embeddings = torch.cat([neg, prompt_embeds], dim=0)
        return prompt_embeddings

    # ------------------------------------------------------------------
    # 内部工具：CFG 的噪声预测（与 DFDiffusion.get_noise_preds 一致）
    # ------------------------------------------------------------------
    def get_noise_preds(
        self,
        latents_noisy: torch.Tensor,
        t: torch.Tensor,
        text_embeddings: torch.Tensor,
        guidance_scale: float = 100.0,
    ) -> torch.Tensor:
        """
        对 IF-UNet 做一次 classifier-free guidance 的噪声预测。

        text_embeddings: 形如 [2, seq, dim]，拼了 [neg, pos]，
        这里会自动扩展到 batch。
        """
        # 这里假设 batch_size = 1，如果你后面想支持更大 batch，可以改写
        # 目前 train_if_score_like_vsd 本身就是单图优化
        if text_embeddings.shape[0] == 2:
            # 扩展到与 latents_noisy batch 匹配
            bs = latents_noisy.shape[0]
            neg = text_embeddings[0:1].expand(bs, -1, -1)
            pos = text_embeddings[1:2].expand(bs, -1, -1)
            text_embeddings = torch.cat([neg, pos], dim=0)  # [2B, seq, dim]

        latent_model_input = torch.cat([latents_noisy] * 2)  # [2B, C, H, W]
        tt = torch.cat([t] * 2)

        noise_pred_6 = self.unet(
            latent_model_input,
            tt,
            encoder_hidden_states=text_embeddings
        ).sample  # [2B, 6, H, W]

        noise_pred_uncond, noise_pred_pos = noise_pred_6.chunk(2)
        # 只取前三个通道（与你的 DFDiffusion.get_sds_loss / get_vsd_loss 一致）
        noise_pred_uncond = noise_pred_uncond[:, :3]
        noise_pred_pos = noise_pred_pos[:, :3]

        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_pos - noise_pred_uncond)
        return noise_pred
    def get_sds_loss(
        self,
        latents: torch.Tensor,        # x_0, 像素空间 [0,1]
        latents_gard: torch.Tensor,   # 一般就等于 latents
        text_embeddings: torch.Tensor,  # [2, seq, dim] = [neg, pos]
        guidance_scale: float = 100.0,
        grad_scale: float = 1.0,
        
        grad_weight=None,
        prompt_weight: float = 0.9,
        grad_weight_scale: float = 0.3,
    ):
        """
        简化版 SDS：完全照你原来 DFDiffusion 的思路，只是去掉了 Normal 权重和自定义梯度那段 AMP trick。
        """

        device = self.device

        # 保持和 VSD 一致：不预先把 [0,1] 映射到 [-1,1]，直接在当前空间上做扩散
        latents_gard = latents_gard.to(device=device, dtype=self.dtype)

        # 采样时间步
        # t = torch.randint(self.min_step, self.max_step + 1, (1,), device=device)
        num_steps = self.num_train_timesteps
        mean = int(0.25 * num_steps)
        std  = int(0.25 * num_steps)

        t = torch.normal(mean=float(mean), std=float(std), size=(1,),
                        device=device)
        t = t.clamp(1, num_steps-1).long()

        # 加噪
        zt = torch.randn_like(latents_gard, device=device)
        alpha_t = self.alphas[t - 1].view(-1, 1, 1, 1).to(self.dtype)  # (1,1,1,1)
        xt = torch.sqrt(alpha_t) * latents_gard + torch.sqrt(1.0 - alpha_t) * zt

        # 半精度
        zt = zt.to(self.dtype)
        xt = xt.to(self.dtype)

        # 预测噪声（CFG）
        noise_pred = self.get_noise_preds(
            xt, t, text_embeddings, guidance_scale=guidance_scale
        )  # [B,3,H,W]

        # 这里 noise_pred 已经只剩 3 通道
        # 经典 SDS 梯度：2 * (eps_theta - eps)   （权重就用常数 1）
        grad = 2.0 * (noise_pred - zt)

        # 通过 MSE(latents_gard, (latents_gard - grad).detach()) 把 grad 施加到 latents_gard
        target = (latents_gard - grad).detach()
        loss = F.mse_loss(latents_gard, target, reduction="mean") * grad_scale

        return loss, float(loss.item())

    # ------------------------------------------------------------------
    # LoRA-VSD 主逻辑：完整复刻 DFDiffusion.get_vsd_loss
    # ------------------------------------------------------------------
    def vsd_loss(
        self,
        latents: torch.Tensor,          # 1x3xHxW, [0,1]，像素空间
        prompt_embeddings: torch.Tensor,  # [2, seq, dim]，encode_prompt() 或 get_text_embeds_VA 拼出来的
        guidance_scale: float = 7.5,      # 建议先用 5~7.5
        grad_scale: float = 1.0,
        generator: torch.Generator = None,
    ):
        """
        LoRA-VSD 损失（数值稳定版）：

        1) t ~ Uniform[min_step, max_step]
        2) z ~ N(0, I)，x_t = q(x_t | x_0=latents, t, z)
        3) LoRA-UNet 在当前 prompt 上微调几步 (text-only denoiser)
        4) 用 base UNet 的 CFG 输出 和 LoRA UNet 的 text-only 输出 计算 grad:
              grad = w(t) * (eps_base - eps_lora_text)
        5) 通过 MSE(latents, (latents - grad).detach()) 把这个 grad 施加到 latents
        """

        device = self.device

        # 保险起见，把输入 latents 限制在 [0,1]
        latents = latents.to(device=device, dtype=self.dtype)
        latents = latents.clamp(0.0, 1.0)

        # 采样时间步
        t = torch.randint(
            self.min_step,
            self.max_step + 1,
            (1,),
            device=device,
            generator=generator,
        )

        # 1. 给 latents 加噪
        # NOTE: avoid randn_like(generator=...) incompat; use torch.randn with generator explicitly.
        noise = torch.randn(
            latents.shape,
            device=device,
            dtype=latents.dtype,
            generator=generator,
        )
        latents_noisy = self.scheduler.add_noise(latents, noise, t)

        # 2. 拆出 text-conditional embedding（忽略 uncond）
        # prompt_embeddings 是 [2, seq, dim] = [neg, pos]
        _, prompt_embeds = prompt_embeddings.chunk(2)

        # -------- Stage 1: 训练 LoRA expert（保持在 self.dtype，一般是 fp16） --------
        self.unet_lora.train()
        self.unet_lora.to(dtype=self.dtype)

        # 训练输入也保持在 self.dtype，上游梯度不用传到 latents / prompt
        latents_noisy_train = latents_noisy.detach().to(self.dtype)
        t_train = t.detach()  # timestep 保持 long 就行
        prompt_embeds_train = prompt_embeds.detach().to(self.dtype)
        noise_train = noise.detach().to(self.dtype)

        for _ in range(self.lora_train_steps):
            self.lora_optimizer.zero_grad()

            noise_pred_lora = self.unet_lora(
                latents_noisy_train,
                t_train,
                encoder_hidden_states=prompt_embeds_train,
            ).sample[:, :3]

            # 数值兜底，避免这里就产生 NaN/Inf
            if not torch.isfinite(noise_pred_lora).all():
                print("[IFVSD] WARNING: non-finite noise_pred_lora in LoRA stage, nan_to_num + clamp")
                noise_pred_lora = torch.nan_to_num(noise_pred_lora, nan=0.0, posinf=0.0, neginf=0.0)
                noise_pred_lora = torch.clamp(noise_pred_lora, -10.0, 10.0)

            loss_lora = F.mse_loss(
                noise_pred_lora,
                noise_train,
                reduction="mean",
            )
            loss_lora.backward()

            torch.nn.utils.clip_grad_norm_(self.unet_lora.parameters(), max_norm=1.0)
            self.lora_optimizer.step()

            # 每步之后对 LoRA 权重做一次清理，防止权重爆掉
            for p in self.unet_lora.parameters():
                if p.requires_grad:
                    p.data = torch.nan_to_num(p.data, nan=0.0, posinf=0.0, neginf=0.0)
                    p.data.clamp_(-2.0, 2.0)

        # ------------------ Stage 2: 用 base/LoRA 计算最终梯度 ------------------
        self.unet_lora.eval()
        self.unet_lora.to(dtype=self.dtype)

        with torch.no_grad():
            # base 模型 CFG 噪声预测
            noise_pred_base = self.get_noise_preds(
                latents_noisy, t, prompt_embeddings, guidance_scale=guidance_scale
            )  # [B,3,H,W]

            # LoRA 模型的 text-only 噪声预测
            noise_pred_lora_text_6 = self.unet_lora(
                latents_noisy,
                t,
                encoder_hidden_states=prompt_embeds,
            ).sample
            noise_pred_lora_text = noise_pred_lora_text_6[:, :3]

        # ---- 先把 noise_pred_* 转成 fp32，并做数值清理 ----
        noise_pred_base_f32 = noise_pred_base.to(torch.float32)
        noise_pred_lora_text_f32 = noise_pred_lora_text.to(torch.float32)

        if not torch.isfinite(noise_pred_base_f32).all() or not torch.isfinite(noise_pred_lora_text_f32).all():
            print("[IFVSD] WARNING: non-finite noise_pred in vsd_loss, applying nan_to_num + clamp")

        noise_pred_base_f32 = torch.nan_to_num(noise_pred_base_f32, nan=0.0, posinf=0.0, neginf=0.0)
        noise_pred_lora_text_f32 = torch.nan_to_num(noise_pred_lora_text_f32, nan=0.0, posinf=0.0, neginf=0.0)

        noise_pred_base_f32 = torch.clamp(noise_pred_base_f32, -10.0, 10.0)
        noise_pred_lora_text_f32 = torch.clamp(noise_pred_lora_text_f32, -10.0, 10.0)

        # w(t) = 1 - alpha_cumprod_t
        w = (1.0 - self.alphas[t]).view(-1, 1, 1, 1).to(torch.float32)
        w = torch.clamp(w, 0.0, 1.0)

        # VSD 梯度（在 fp32 中算）
        grad_f32 = w * (noise_pred_base_f32 - noise_pred_lora_text_f32)

        # 再做一次限幅，避免极端大梯度
        grad_f32 = torch.nan_to_num(grad_f32, nan=0.0, posinf=0.0, neginf=0.0)
        grad_f32 = torch.clamp(grad_f32, -1e3, 1e3)

        # target = (latents - grad)，注意 latents 在 fp32 中参加 loss
        latents_f32 = latents.to(torch.float32)
        target_f32 = (latents_f32 - grad_f32).detach()

        loss = F.mse_loss(latents_f32, target_f32, reduction="mean") * grad_scale

        return loss, float(loss.item())

