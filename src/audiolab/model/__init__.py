"""Network construction is lazy so the tokenizer can run without a model."""


def build_model(config, vocabulary=None):
    from audiolab.config.models import EventARConfig, TwoStageConfig

    if isinstance(config, TwoStageConfig):
        from .two_stage import TwoStage

        return TwoStage(config)
    if isinstance(config, EventARConfig):
        from .e2e_ar import EventAR

        if vocabulary is None or not len(vocabulary):
            raise ValueError("AR requires a nonempty training vocabulary")
        return EventAR(config, len(vocabulary))
    raise TypeError(f"Unsupported model configuration {type(config).__name__}")
