import gc

import torch
from ultralytics.models.sam import SAM3SemanticPredictor


class SamSingleton:
    _instance = None
    _model = None

    def __new__(cls, model_path: str = None, conf_thresh: float = 0.25, save_flag: bool = False):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            if model_path is None:
                raise ValueError("Model path must be provided on first initialization.")
            overrides = dict(
                conf=conf_thresh, task="segment", mode="predict", model=model_path, half=True, save=save_flag
            )
            cls._model = SAM3SemanticPredictor(overrides=overrides)
        return cls._instance

    @classmethod
    def reset(cls):
        """Fully release the SAM model from VRAM. Setting only ``_instance`` to
        None leaves ``_model`` (and its CUDA allocation) alive, so callers that
        re-instantiate between runs leak the whole model."""
        model = getattr(cls._model, "model", None)
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        cls._model = None
        cls._instance = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def predict(self, path_to_image: str = None, prompt_filter: str = None):
        self._model.set_image(path_to_image)
        return self._model(text=[prompt_filter])


if __name__ == "__main__":
    # settings
    model_path = "resources/sam3.pt"
    conf_thresh = 0.05
    save_flag = False
    path_to_image = "data/datasets/african-wildlife_zebra/images/test/2 (290).jpg"
    prompt_filter = "zebra"

    # init model
    model_sam = SamSingleton(model_path=model_path, conf_thresh=conf_thresh, save_flag=save_flag)

    # inference
    results = model_sam.predict(path_to_image=path_to_image, prompt_filter=prompt_filter)
    print(results[0].boxes.conf)
