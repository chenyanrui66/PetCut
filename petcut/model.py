"""Independent single-point batches and joint prompts for one edited instance."""

import warnings
from petcut.paths import BASE, decoder_path

import numpy as np
import torch

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Overwriting tiny_vit_.* in registry.*")
    from mobile_sam import sam_model_registry
    from mobile_sam.utils.transforms import ResizeLongestSide


class PetModel:
    def __init__(self, device="auto", decoder=None):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.net = sam_model_registry["vit_t"]()
        # Refresh cached TinyViT attention biases after loading pretrained weights.
        self.net.load_state_dict(
            torch.load(BASE, map_location="cpu", weights_only=True)
        )
        self.multimask = False
        if decoder:
            ck = torch.load(decoder_path(decoder), map_location="cpu", weights_only=True)
            self.multimask = ck.get("multimask", False)
            self.net.mask_decoder.load_state_dict(ck["decoder"])
        self.net.to(self.device).eval().requires_grad_(False)
        self.resize = ResizeLongestSide(self.net.image_encoder.img_size)

    def trainable(self):
        dec = self.net.mask_decoder
        dec.requires_grad_(True)
        self.multimask = True
        dec.output_hypernetworks_mlps[0].requires_grad_(False)
        return [p for p in dec.parameters() if p.requires_grad]

    @torch.no_grad()
    def encode(self, rgb):
        arr = self.resize.apply_image(rgb)
        x = torch.as_tensor(arr, device=self.device).permute(2, 0, 1)[None].float()
        embedding = self.net.image_encoder(self.net.preprocess(x))
        return embedding, arr.shape[:2], rgb.shape[:2]

    def _predict(self, features, points, multimask):
        xy = np.asarray(points, dtype="float32").reshape(-1, 1, 2)
        return self._decode_prompts(features, xy, np.ones(xy.shape[:2]), multimask)

    def _decode_prompts(self, features, xy, labels, multimask, previous=None):
        emb, _, original = features
        xy = self.resize.apply_coords(xy, original)
        coords = torch.as_tensor(xy, dtype=torch.float32, device=self.device)
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        if previous is not None:
            previous = previous.to(device=self.device, dtype=emb.dtype)
        with torch.no_grad():
            sparse, dense = self.net.prompt_encoder(
                points=(coords, labels), boxes=None, masks=previous
            )
            pe = self.net.prompt_encoder.get_dense_pe()
        return self.net.mask_decoder(
            image_embeddings=emb,
            image_pe=pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
        )

    @torch.no_grad()
    def initial_predictions(self, features, points):
        """K independent prompts, preserving low logits for the chosen candidate."""
        low, scores = self._predict(features, points, self.multimask)
        return self.net.postprocess_masks(low, *features[1:]), scores, low

    @torch.no_grad()
    def decode_interactive(self, features, points, labels, previous=None):
        """One group of N foreground/background points, optionally with mask input."""
        xy = np.asarray(points, dtype=np.float32)[None]
        tags = np.asarray(labels)[None]
        if (xy.ndim != 3 or xy.shape[-1] != 2 or xy.shape[:2] != tags.shape
                or not np.isin(tags, [0, 1]).all() or not (tags == 1).any()):
            raise ValueError("Expected paired points and binary labels with a foreground point")
        low, scores = self._decode_prompts(features, xy, tags, self.multimask, previous)
        return self.net.postprocess_masks(low, *features[1:])[0], scores[0], low

    def decode_candidates(self, features, points):
        low, scores = self._predict(features, points, True)
        return self.net.postprocess_masks(low, *features[1:]), scores

    def decode(self, features, points):
        low, scores = self._predict(features, points, self.multimask)
        if self.multimask:
            rows = torch.arange(len(scores), device=scores.device)
            low = low[rows, scores.argmax(dim=1)].unsqueeze(1)
        return self.net.postprocess_masks(low, *features[1:])[:, 0]
