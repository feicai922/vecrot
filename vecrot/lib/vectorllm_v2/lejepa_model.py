"""32M LeJEPA ViT-S/16 + OccamDualNGP + 9.69M Qwen3ForCausalLM."""
from __future__ import annotations

import json
import shutil
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file
from timm.models.vision_transformer import VisionTransformer
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .config import ProjectorConfig
from .geometry import parse_polygon
from .instance_memory import OccamDualNGP
from .pair_exchange import PairExchange
from .modeling import ProjectorModel, prepare_inputs_labels_for_multimodal_vectorllm
from .multiregion_data import MultiRegionDataset

DEFAULT_LEJEPA_DIR = "/data1/wzh26/model_zoo/lejepa-vits16-pretrain-in1k"
DEFAULT_RADIO_DIR = "/home/wzh26/models/c-radio_v4_so400m"
DEFAULT_VOCAB_SRC = "/data1/wzh26/vectorllm_v2/work_dirs/vocab_prune/official_vocab"
TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def ensure_clean_vocab_dir(dst_dir: str | Path, src_dir: str = DEFAULT_VOCAB_SRC) -> Path:
    """Copy only tokenizer assets (skipping custom auto_map config.json) so AutoTokenizer loads cleanly."""
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    src = Path(src_dir)
    for fn in TOKENIZER_FILES:
        s = src / fn
        d = dst / fn
        if s.exists() and not d.exists():
            shutil.copy2(s, d)
    return dst


def load_lejepa_trunk(weights_dir: str = DEFAULT_LEJEPA_DIR) -> VisionTransformer:
    wpath = Path(weights_dir) / "model.safetensors"
    weights = load_file(str(wpath), device="cpu")
    trunk_sd = {
        k.removeprefix("backbone."): v
        for k, v in weights.items()
        if not k.startswith("backbone.cva_module_proj.")
    }
    trunk = VisionTransformer(
        img_size=224,
        patch_size=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        num_classes=0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    trunk.load_state_dict(trunk_sd, strict=True)
    trunk.patch_embed.strict_img_size = False
    trunk.eval().requires_grad_(False)
    return trunk


class RadioTrunk(nn.Module):
    """C-RADIOv4 (nvidia RADIOModel) wrapper exposing embed / forward_blocks for encode_vision."""

    def __init__(self, repo_dir: str = DEFAULT_RADIO_DIR):
        super().__init__()
        from transformers import AutoModel
        ro = AutoModel.from_pretrained(str(repo_dir), trust_remote_code=True)
        rm = ro.radio_model
        self.input_conditioner = rm.input_conditioner
        self.vt = rm.model
        self.feat_norm = rm.feature_normalizer
        pg = self.vt.patch_generator
        # 前缀 token 数（cls + registers）: patch_generator 输出 [prefix + N, D]
        self.num_prefix = int(getattr(pg, "num_skip", 0))
        self.dim = int(self.vt.embed_dim)

    def embed(self, rgb: torch.Tensor) -> torch.Tensor:
        h = self.input_conditioner(rgb)
        return self.vt.patch_generator(h)

    def forward_blocks(self, tok: torch.Tensor) -> torch.Tensor:
        y = self.vt.patch_drop(tok)
        y = self.vt.norm_pre(y)
        y = self.vt.blocks(y)
        y = self.vt.norm(y)
        return y


class LeJEPAVectorModel(nn.Module):
    """32.04M lightweight contour generator: LeJEPA ViT-S/16 + OccamDualNGP + Projector + 9.69M Qwen3."""

    def __init__(
        self,
        vocab_size: int,
        bos_token_id: Optional[int],
        eos_token_id: int,
        pad_token_id: int,
        pixel_idx: int,
        lejepa_dir: str = DEFAULT_LEJEPA_DIR,
        vision_arch: str = "lejepa_s16",
        radio_dir: str = DEFAULT_RADIO_DIR,
        use_ngp: bool = False,
        use_pre: bool = True,
        use_post: bool = True,
        pre_cap: float = 0.10,
        res_cap: float = 0.25,
        ngp_hidden: int = 48,
        ngp_in_ch: int = 2,
        pe_mode: str = "off",
        ngp_proj_dim: int = 192,
        post_support_mask: bool = False,
        unfreeze_vision: bool = False,
        local_res: int = 128,
        lm_layers: int = 6,
        lm_hidden: int = 384,
        lm_intermediate: int = 1024,
        lm_heads: int = 6,
        lm_kv_heads: int = 2,
    ):
        super().__init__()
        self.pixel_idx = int(pixel_idx)
        self.use_ngp = bool(use_ngp)
        self.pe_mode = str(pe_mode)
        self.use_pre = bool(use_pre)
        self.use_post = bool(use_post)
        self.post_support_mask = bool(post_support_mask)
        self.unfreeze_vision = bool(unfreeze_vision)
        self.local_res = int(local_res)
        self.n_vis = int((self.local_res // 16) ** 2)
        self.vision_arch = str(vision_arch)
        self.radio_dir = str(radio_dir)
        self.arch_meta = {
            "arch": "lejepa_vits16_qwen3",
            "lejepa_dir": str(lejepa_dir),
            "vision_arch": str(vision_arch),
            "radio_dir": str(radio_dir),
            "vocab_size": int(vocab_size),
            "pixel_idx": int(pixel_idx),
            "bos_token_id": bos_token_id,
            "eos_token_id": int(eos_token_id),
            "pad_token_id": int(pad_token_id),
            "use_ngp": bool(use_ngp),
            "use_pre": bool(use_pre),
            "use_post": bool(use_post),
            "pre_cap": float(pre_cap),
            "res_cap": float(res_cap),
            "ngp_hidden": int(ngp_hidden),
            "ngp_in_ch": int(ngp_in_ch),
            "pe_mode": str(pe_mode),
            "ngp_proj_dim": int(ngp_proj_dim),
            "post_support_mask": bool(post_support_mask),
            "unfreeze_vision": bool(unfreeze_vision),
            "local_res": self.local_res,
            "n_vis": self.n_vis,
            "lm_layers": int(lm_layers),
            "lm_hidden": int(lm_hidden),
            "lm_intermediate": int(lm_intermediate),
            "lm_heads": int(lm_heads),
            "lm_kv_heads": int(lm_kv_heads),
        }

        if self.vision_arch == "lejepa_s16":
            self.vision_model = load_lejepa_trunk(lejepa_dir)
            self.vision_dim = 384
        elif self.vision_arch == "radio_v4_so400m":
            self.vision_model = RadioTrunk(radio_dir)
            self.vision_dim = int(self.vision_model.dim)
        else:
            raise ValueError(f"unknown vision_arch: {self.vision_arch}")
        if unfreeze_vision:
            self.vision_model.train().requires_grad_(True)
        self.arch_meta["vision_dim"] = int(self.vision_dim)

        self.visual_pos_embeddings = nn.Embedding(self.n_vis, self.vision_dim)
        nn.init.zeros_(self.visual_pos_embeddings.weight)

        self.instance_memory: Optional[OccamDualNGP] = None
        if use_ngp:
            self.instance_memory = OccamDualNGP(
                embed_dim=self.vision_dim,
                vis_dim=self.vision_dim,
                hidden=ngp_hidden,
                proj_dim=ngp_proj_dim,
                in_ch=int(ngp_in_ch),
                patch_size=16,
                pre_cap=pre_cap,
                res_cap=res_cap,
                gate_film=True,
            )

        self.pair_exchange = PairExchange(d=self.vision_dim) if self.pe_mode != "off" else None

        self.projector = ProjectorModel(
            ProjectorConfig(visual_hidden_size=self.vision_dim, llm_hidden_size=lm_hidden, depth=2)
        )
        qcfg = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=lm_hidden,
            intermediate_size=lm_intermediate,
            num_hidden_layers=lm_layers,
            num_attention_heads=lm_heads,
            num_key_value_heads=lm_kv_heads,
            head_dim=lm_hidden // lm_heads,
            max_position_embeddings=max(256, self.n_vis + 128),
            tie_word_embeddings=True,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_sliding_window=False,
            attention_dropout=0.0,
            attention_bias=False,
        )
        self.language_model = Qwen3ForCausalLM(qcfg)
        self.language_model.tie_weights()

    def encode_vision(self, rgb, memory_maps=None, aux_out=None):
        loc, _s = self._vision_to_loc(rgb, memory_maps=memory_maps, aux_out=aux_out)
        return self.projector(loc)

    def encode_vision_pe(self, rgb, memory_maps, pe, aux_out=None):
        """PairExchange 版视觉编码：目标 + G-1 个邻居裁片共同编码，在 post 之后互传消息，只取目标行。"""
        b = rgb.shape[0]
        pv_n = pe["pv"]                       # [b, G-1, 3, H, W]
        mem_n = pe.get("mem")                 # [b, G-1, 2, 128, 128]
        gh = 1 + int(pv_n.shape[1])
        pv_all = torch.cat([rgb.unsqueeze(1), pv_n], dim=1).reshape(b * gh, *rgb.shape[1:])
        mm_all = None
        if memory_maps is not None and mem_n is not None:
            mm_all = torch.cat([memory_maps.unsqueeze(1), mem_n], dim=1).reshape(b * gh, *memory_maps.shape[1:])
        loc, s = self._vision_to_loc(pv_all, memory_maps=mm_all, aux_out=aux_out)
        links = pe["links"].reshape(b * gh, -1)
        off = (torch.arange(b, device=links.device) * gh).repeat_interleave(gh)
        links_flat = torch.where(links >= 0, links + off[:, None], links)
        crop = pe["crop"].reshape(b * gh, 5).float()
        obb = pe["obb"].reshape(b * gh, 5).float()
        loc = self.pair_exchange(loc, crop, obb, links_flat, mode=self.pe_mode)
        loc0 = loc.view(b, gh, *loc.shape[1:])[:, 0]
        return self.projector(loc0)

    def _vision_to_loc(self, rgb, memory_maps=None, aux_out=None):
        """视觉塔 + (pre/post) NGP，返回 projector 之前的 loc 与网格边长 s。"""
        if rgb.ndim == 5:
            rgb = rgb.squeeze(1)
        radio_tok = None
        if self.vision_arch == "lejepa_s16":
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x = self.vision_model.patch_embed((rgb - mean) / std)
        else:
            radio_tok = self.vision_model.embed(rgb)
            x = radio_tok[:, self.vision_model.num_prefix:]
        if self.instance_memory is not None and memory_maps is not None and self.use_pre:
            dp = self.instance_memory.forward_pre(
                memory_maps, x, target_hw=tuple(rgb.shape[-2:]), aux_out=aux_out
            )
            x = x + dp.to(dtype=x.dtype, device=x.device)
        b, n, d = x.shape
        s = int(round(n ** 0.5))
        if s * s != n:
            raise ValueError(f"Expected square token grid, got n={n}")
        if self.vision_arch != "lejepa_s16":
            y = self.vision_model.forward_blocks(torch.cat([radio_tok[:, :self.vision_model.num_prefix], x], dim=1))
            loc = y[:, self.vision_model.num_prefix:]
            loc = loc + self.visual_pos_embeddings.weight.unsqueeze(0).to(dtype=loc.dtype, device=loc.device)
            return self._ngp_post_only(loc, memory_maps, aux_out, s), s
        pos = self.vision_model.pos_embed
        if n != pos.shape[1] - 1:
            grid = pos[:, 1:].float().reshape(1, 14, 14, d).permute(0, 3, 1, 2)
            grid = F.interpolate(
                grid,
                scale_factor=(s + 0.1) / 14.0,
                mode="bicubic",
                align_corners=False,
                antialias=False,
            )
            pos = torch.cat((pos[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)
        seq = torch.cat((self.vision_model.cls_token.expand(b, -1, -1), x), dim=1)
        seq = self.vision_model.pos_drop(seq + pos.to(dtype=seq.dtype, device=seq.device))
        loc = self.vision_model.norm(self.vision_model.blocks(seq))[:, 1:]
        loc = loc + self.visual_pos_embeddings.weight.unsqueeze(0).to(dtype=loc.dtype, device=loc.device)
        return self._ngp_post_only(loc, memory_maps, aux_out, s), s

    def _ngp_post_only(self, loc, memory_maps, aux_out, s):
        if self.instance_memory is not None and memory_maps is not None and self.use_post:
            out_loc = self.instance_memory.forward_post(loc, memory_maps, aux_out=aux_out)
            if self.post_support_mask:
                res = out_loc - loc
                prox = memory_maps[:, 1:2].float()
                support = F.adaptive_max_pool2d(prox, (s, s)).flatten(2).transpose(1, 2).to(res.dtype)
                loc = loc + res * support
            else:
                loc = out_loc
        elif aux_out is not None and isinstance(aux_out, dict) and memory_maps is not None and self.instance_memory is not None:
            aux_out.setdefault("has_nbr", self.instance_memory._has_nbr(memory_maps))
        return loc

    def _ngp_post_and_project(self, loc, memory_maps, aux_out, s):
        if self.instance_memory is not None and memory_maps is not None and self.use_post:
            out_loc = self.instance_memory.forward_post(loc, memory_maps, aux_out=aux_out)
            if self.post_support_mask:
                res = out_loc - loc
                prox = memory_maps[:, 1:2].float()
                support = F.adaptive_max_pool2d(prox, (s, s)).flatten(2).transpose(1, 2).to(res.dtype)
                loc = loc + res * support
            else:
                loc = out_loc
        elif aux_out is not None and isinstance(aux_out, dict) and memory_maps is not None and self.instance_memory is not None:
            aux_out.setdefault("has_nbr", self.instance_memory._has_nbr(memory_maps))
        return self.projector(loc)

    def build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        memory_maps: Optional[torch.Tensor] = None,
        aux_out: Optional[dict] = None,
        pe: Optional[dict] = None,
    ) -> dict:
        if pe is None:
            vis = self.encode_vision(pixel_values, memory_maps=memory_maps, aux_out=aux_out)
        else:
            vis = self.encode_vision_pe(pixel_values, memory_maps, pe, aux_out)
        emb_dtype = self.language_model.get_input_embeddings().weight.dtype
        return prepare_inputs_labels_for_multimodal_vectorllm(
            llm=self.language_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pixel_values=vis.to(emb_dtype),
            pixel_token_id=self.pixel_idx,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        memory_maps: Optional[torch.Tensor] = None,
        aux_out: Optional[dict] = None,
        pe: Optional[dict] = None,
    ):
        llm_in = self.build_inputs_embeds(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            pe=pe,
            labels=labels,
            memory_maps=memory_maps,
            aux_out=aux_out,
        )
        return self.language_model(
            inputs_embeds=llm_in["inputs_embeds"],
            attention_mask=llm_in["attention_mask"],
            use_cache=False,
            return_dict=True,
        )

    @torch.inference_mode()
    def greedy_generate(
        self,
        prefix_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        tok,
        memory_maps: Optional[torch.Tensor] = None,
        max_new_tokens: int = 48,
        vis: Optional[torch.Tensor] = None,
    ) -> Tuple[List[str], List[int]]:
        """Fast batched greedy decoding with dynamic KV cache for fixed-length perbox prefix."""
        b = int(pixel_values.shape[0]) if vis is None else int(vis.shape[0])
        if prefix_ids.ndim == 1:
            prefix_ids = prefix_ids.unsqueeze(0).expand(b, -1)
        attn = torch.ones_like(prefix_ids, dtype=torch.long)
        if vis is not None:
            emb_dtype = self.language_model.get_input_embeddings().weight.dtype
            llm_in = prepare_inputs_labels_for_multimodal_vectorllm(
                llm=self.language_model,
                input_ids=prefix_ids,
                attention_mask=attn,
                labels=None,
                pixel_values=vis.to(emb_dtype),
                pixel_token_id=self.pixel_idx,
            )
        else:
            llm_in = self.build_inputs_embeds(
                input_ids=prefix_ids,
                pixel_values=pixel_values,
                attention_mask=attn,
                memory_maps=memory_maps,
            )
        eos_id = int(self.arch_meta["eos_token_id"])
        pad_id = int(self.arch_meta["pad_token_id"])

        out = self.language_model(
            inputs_embeds=llm_in["inputs_embeds"],
            attention_mask=attn,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        finished = (next_tok == eos_id)
        gen = [next_tok]
        gen_lens = torch.where(finished, torch.ones_like(next_tok), torch.full_like(next_tok, max_new_tokens))

        for step_i in range(1, max_new_tokens):
            if bool(finished.all()):
                break
            cur_in = torch.where(finished, pad_id, next_tok).unsqueeze(1)
            attn = torch.cat([attn, (~finished).long().unsqueeze(1)], dim=1)
            out = self.language_model(
                input_ids=cur_in,
                attention_mask=attn,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            newly_done = (~finished) & (next_tok == eos_id)
            gen_lens = torch.where(newly_done, torch.full_like(gen_lens, step_i + 1), gen_lens)
            finished = finished | newly_done
            gen.append(torch.where(finished & (~newly_done), pad_id, next_tok))

        seq = torch.stack(gen, dim=1).cpu().tolist()
        lens = gen_lens.cpu().tolist()
        texts = [tok.decode(row[:ln], skip_special_tokens=False) for row, ln in zip(seq, lens)]
        return texts, lens

    def param_counts(self) -> Dict[str, int]:
        def cnt(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        return {
            "vision": cnt(self.vision_model),
            "pos_embed": cnt(self.visual_pos_embeddings),
            "ngp": cnt(self.instance_memory),
            "projector": cnt(self.projector),
            "lm": cnt(self.language_model),
            "total": cnt(self),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def save_checkpoint(self, out_dir: str | Path, tok, extra_meta: Optional[dict] = None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("vision_model.") or self.unfreeze_vision}
        torch.save(sd, out / "trainable.pt")
        (out / "arch.json").write_text(json.dumps(self.arch_meta, indent=2), encoding="utf-8")
        if extra_meta is not None:
            (out / "meta.json").write_text(json.dumps(extra_meta, indent=2), encoding="utf-8")
        ensure_clean_vocab_dir(out)

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str | Path, device: str = "cuda:0", override_ngp: Optional[dict] = None) -> Tuple["LeJEPAVectorModel", AutoTokenizer]:
        ckpt = Path(ckpt_dir)
        meta = json.loads((ckpt / "arch.json").read_text(encoding="utf-8"))
        if override_ngp:
            meta.update(override_ngp)
        vocab_dir = ensure_clean_vocab_dir(ckpt)
        tok = AutoTokenizer.from_pretrained(str(vocab_dir), local_files_only=True)
        model = cls(
            vocab_size=meta["vocab_size"],
            bos_token_id=meta["bos_token_id"],
            eos_token_id=meta["eos_token_id"],
            pad_token_id=meta["pad_token_id"],
            pixel_idx=meta["pixel_idx"],
            lejepa_dir=meta.get("lejepa_dir", DEFAULT_LEJEPA_DIR),
            vision_arch=meta.get("vision_arch", "lejepa_s16"),
            radio_dir=meta.get("radio_dir", DEFAULT_RADIO_DIR),
            use_ngp=meta["use_ngp"],
            use_pre=meta.get("use_pre", True),
            use_post=meta.get("use_post", True),
            pre_cap=meta.get("pre_cap", 0.10),
            res_cap=meta.get("res_cap", 0.25),
            ngp_hidden=meta.get("ngp_hidden", 48),
            ngp_in_ch=meta.get("ngp_in_ch", 2),
            pe_mode=meta.get("pe_mode", "off"),
            ngp_proj_dim=meta.get("ngp_proj_dim", 192),
            post_support_mask=meta.get("post_support_mask", False),
            unfreeze_vision=meta.get("unfreeze_vision", False),
            local_res=int(meta.get("local_res", 128)),
            lm_layers=meta.get("lm_layers", 6),
            lm_hidden=meta.get("lm_hidden", 384),
            lm_intermediate=meta.get("lm_intermediate", 1024),
            lm_heads=meta.get("lm_heads", 6),
            lm_kv_heads=meta.get("lm_kv_heads", 2),
        )
        sd = torch.load(ckpt / "trainable.pt", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("vision_model.") and not k.startswith("pair_exchange.")]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing keys in {ckpt}: {bad_missing[:10]}")
        if unexpected:
            raise RuntimeError(f"Unexpected extra keys in {ckpt}: {unexpected[:10]}")
        return model.to(device).eval(), tok


def perbox_prompt_prefix(n_vis: int = 64) -> str:
    return (
        "<|im_start|>user\n"
        + "<pixel>" * n_vis
        + "\n"
        + MultiRegionDataset.PERBOX_INSTR
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
