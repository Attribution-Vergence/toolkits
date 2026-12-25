import torch
import torch.nn as nn
from typing import List, Union, Optional
from surrogate_models.vlm_model_loader import AbstractVLM

# CLIP default normalization parameters
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

class OpenCLIPWrapper(AbstractVLM):
    """
    OpenCLIP wrapper (using mlfoundations/open_clip).
    """

    def __init__(
        self,
        model_name: str,
        pretrained: str = "",
        device: str = "cuda",
        **kwargs
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.clip_model = None
        self.preprocess = None
        super().__init__(model_name, device, **kwargs)

    def load_model(self, **kwargs):
        import open_clip
        from surrogate_models.models_code.modeling_open_clip import instrument_open_clip_residuals

        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained
        )
        instrument_open_clip_residuals(self.clip_model)
        self.clip_model.to(self.device)
        self.clip_model.eval()
        self.clip_model = self.clip_model.float()

        self.image_mean = CLIP_MEAN
        self.image_std = CLIP_STD
        # TODO: Config this specifically. now is default convnext-L-D 256x256
        if 'convnext' in self.model_name.lower():
            self.target_size = (256, 256)
            self._hidden_size = 768
        else:
            self.target_size = (224, 224)
            self._hidden_size = 768

    def encode_image(self, image_tensors: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
        image_tensors = self.preprocess_tensor(image_tensors)
        return self.clip_model.encode_image(image_tensors)

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        import open_clip
        text_tokens = open_clip.get_tokenizer(self.model_name)(texts).to(self.device)
        return self.clip_model.encode_text(text_tokens)

    def compute_similarity(self, image_tensors: Union[torch.Tensor, List[torch.Tensor]], texts: List[str]) -> torch.Tensor:
        image_features = self.encode_image(image_tensors)
        text_features = self.encode_text(texts)
        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        logit_scale = self.clip_model.logit_scale.exp()
        return logit_scale * image_features @ text_features.t()

    @property
    def is_contrastive(self) -> bool:
        return True

    @property
    def hidden_size(self) -> int:
        return self._hidden_size
